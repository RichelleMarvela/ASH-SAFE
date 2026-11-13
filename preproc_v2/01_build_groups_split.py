"""Step 1 (v2): evidence-based session grouping + group-level split.

Reads RAW data only (not v1 outputs). Writes results_preprocess_v2/split/* and the 'generated'
sections of preproc_config_v2.json.
"""
import sys, os, re, random, itertools, datetime, json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *

cfg = load_config(); G = cfg["grouping"]
RAW = PROJECT_ROOT / cfg["paths"]["raw_root"]
OUT = PROJECT_ROOT / cfg["paths"]["results_dir"] / "split"; OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- triplets (independent discovery from RAW)
trip = discover_triplets(cfg)
assert len(trip) == cfg["dataset"]["expected_frames"] and trip.sequence.nunique() == cfg["dataset"]["expected_sequences"], (len(trip), trip.sequence.nunique())
v1 = pd.read_csv(PROJECT_ROOT / cfg["paths"]["archive_dir"] / "preprocessing_output_v1/metadata/preprocessing_manifest.csv", dtype={"frame_id": str})
same = set(zip(trip.sequence, trip.frame_id)) == set(zip(v1.sequence, v1.frame_id))
print(f"[triplets] discovered from RAW: {len(trip)} frames / {trip.sequence.nunique()} sequences; identical to v1 manifest keys: {same}")
assert same
v1_split = dict(zip(v1.sequence, v1.split))


# ---------------------------------------------------------------- per-frame foreground ratio (for split balancing only)
def raw_fg_ratio(rel):
    with Image.open(RAW / rel) as im:
        if im.format == "JPEG":
            im.draft("L", (im.size[0] // 4, im.size[1] // 4))
        return float((np.asarray(im.convert("L")) > cfg["mask"]["mask_threshold"]).mean())


trip["fg_ratio"] = [raw_fg_ratio(p) for p in trip.source_manual_mask_path]
print(f"[balance] per-frame raw foreground ratio computed (median {trip.fg_ratio.median():.4f}, mean {trip.fg_ratio.mean():.4f})")

# ---------------------------------------------------------------- time + visual descriptor per sequence
def exif_dt(im):
    ex = im.getexif()
    if not ex:
        return None
    sub = ex.get_ifd(0x8769)
    s = sub.get(36867) or ex.get(306)
    return datetime.datetime.strptime(s, "%Y:%m:%d %H:%M:%S").timestamp() if s else None


def thumb(im):
    if im.format == "JPEG":
        im.draft("RGB", (im.size[0] // 8, im.size[1] // 8))
    return np.asarray(im.convert("RGB").resize((64, 36), BILINEAR), np.float32)


info = {}
for seq, g in trip.groupby("sequence"):
    ex, mt, th = [], [], []
    for p in g.source_image_path:
        fp = RAW / p
        with Image.open(fp) as im:
            ex.append(exif_dt(im)); th.append(thumb(im))
        mt.append(os.path.getmtime(fp))
    has_exif = all(e is not None for e in ex)
    if has_exif:
        agree = float(np.max(np.abs(np.array(ex) - np.array(mt)))); times, src = np.array(ex), "exif"
    else:
        agree, times = None, np.array(mt)
        yr = re.search(r"(?:19|20)\d\d", seq); fy = datetime.datetime.fromtimestamp(float(np.mean(mt))).year
        src = "mtime_invalid" if (yr and int(yr.group()) != fy) else "mtime_plausible"
    info[seq] = dict(sequence=seq, volcano=volcano_of(seq), camera=camera_of(seq), clip_base=clip_base_of(seq), n_frames=len(g),
                     t_start=times.min(), t_end=times.max(), time_source=src, exif_vs_mtime_max_abs_s=agree,
                     desc=np.median(np.stack(th), 0))
S = pd.DataFrame([{k: v for k, v in d.items() if k != "desc"} for d in info.values()]).set_index("sequence")
ex_rows = S[S.time_source == "exif"]
print(f"[time] sequences with EXIF DateTimeOriginal: {len(ex_rows)}/{len(S)}; max |mtime-EXIF| over those: {ex_rows.exif_vs_mtime_max_abs_s.max():.1f}s")
print("[time] time_source counts:", S.time_source.value_counts().to_dict())


# ---------------------------------------------------------------- link rules
def evaluate_links(P):
    rows = []
    valid = lambda r: r.time_source in ("exif", "mtime_plausible")
    for a, b in itertools.combinations(list(info), 2):
        A, B = S.loc[a], S.loc[b]
        if A.volcano != B.volcano:
            continue
        d = float(np.abs(info[a]["desc"] - info[b]["desc"]).mean())
        both_valid = valid(A) and valid(B)
        gap = max(0.0, max(A.t_start, B.t_start) - min(A.t_end, B.t_end)) / 60.0 if both_valid else float("nan")
        both_exif = A.time_source == "exif" and B.time_source == "exif"
        same_cam = A.camera == B.camera
        ev = []
        if same_cam and both_exif and gap <= P["exif"]:
            ev.append(("CONFIRMED", f"exif_gap={gap:.1f}min<={P['exif']}"))
        if same_cam and A.clip_base == B.clip_base and a != b:
            ok = (gap <= P["sib_gap"]) if both_exif else (d <= P["sib_d"])
            if ok:
                ev.append(("CONFIRMED" if both_exif else "PROBABLE", "name_sibling(" + (f"exif_gap={gap:.1f}min" if both_exif else f"visual_d={d:.1f}") + ")"))
        if same_cam and both_valid and not both_exif and gap <= P["weak"]:
            ev.append(("PROBABLE", f"mtime_gap={gap:.1f}min<={P['weak']} (file time plausible, unverified; time-only)"))
        if same_cam and both_valid and d <= P["strict"] and gap <= P["strict_gap"]:
            ev.append(("PROBABLE", f"visual_d={d:.1f}<={P['strict']}&gap={gap:.1f}min<={P['strict_gap']}"))
        if d <= P["dup"]:
            ev.append(("PROBABLE", f"near_duplicate_scene_d={d:.1f}<={P['dup']}"))
        rows.append(dict(seq_a=a, seq_b=b, volcano=A.volcano, same_camera=same_cam, gap_min=round(gap, 1) if gap == gap else None, visual_dist=round(d, 2),
                         linked=bool(ev), evidence_level=("CONFIRMED" if any(e[0] == "CONFIRMED" for e in ev) else "PROBABLE" if ev else ""),
                         evidence="; ".join(e[1] for e in ev)))
    return pd.DataFrame(rows)


def components(links):
    parent = {s: s for s in info}

    def f(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for r in links[links.linked].itertuples():
        parent[f(r.seq_a)] = f(r.seq_b)
    comp = {}
    for s in info:
        comp.setdefault(f(s), []).append(s)
    return list(comp.values())


def mk(e, w, s, sg, dup, sb=60, sd=25):
    return dict(exif=e, weak=w, strict=s, strict_gap=sg, dup=dup, sib_gap=sb, sib_d=sd)


P0 = mk(G["confirmed_exif_gap_min"], G["plausible_mtime_gap_min"], G["visual_strict_distance"], G["visual_strict_gap_min"], G["near_duplicate_distance"],
        G["name_sibling_max_exif_gap_min"], G["name_sibling_max_visual_distance"])
links = evaluate_links(P0)
comps = components(links)

sens = []
MOD = mk(30, 15, 10, 60, 5, 60, 25)
for name, P in [("loose (exif15/mtime10/strict8)", mk(15, 10, 8, 30, 3, 30, 20)), ("moderate (exif30/mtime15/strict10)", MOD), ("FINAL leakage-averse (exif45/mtime30/strict12)", P0)]:
    c = components(evaluate_links(P))
    sens.append(dict(setting=name, n_groups=len(c), n_multi_sequence_groups=sum(len(x) > 1 for x in c),
                     largest_group_sequences=max(len(x) for x in c), largest_group_frames=max(int(S.loc[x, "n_frames"].sum()) for x in c)))
sens = pd.DataFrame(sens)
_cons = evaluate_links(MOD)
_cons_only = links[links.linked].merge(_cons[_cons.linked][["seq_a", "seq_b"]], on=["seq_a", "seq_b"], how="left", indicator=True)
_cons_only = _cons_only[_cons_only["_merge"] == "left_only"].drop(columns="_merge")
_cons_only.to_csv(OUT / "grouping_links_final_vs_moderate.csv", index=False)
print("[grouping] links in FINAL but not in the moderate setting:", len(_cons_only)); print(_cons_only[["seq_a", "seq_b", "gap_min", "visual_dist", "evidence"]].to_string(index=False))
print("[grouping] threshold sensitivity\n", sens.to_string(index=False))

groups = []
for i, c in enumerate(sorted(comps, key=lambda c: (volcano_of(sorted(c)[0]), sorted(c)[0]))):
    groups.append(dict(group_id=f"G{i + 1:02d}", sequences=sorted(c)))
gid_of = {s: g["group_id"] for g in groups for s in g["sequences"]}
mapping = S.reset_index().copy()
mapping["session_group"] = mapping.sequence.map(gid_of)
mapping["t_start"] = mapping.t_start.map(lambda t: datetime.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S"))
mapping["t_end"] = mapping.t_end.map(lambda t: datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S"))
lk = links[links.linked]


def evid(s):
    r = lk[(lk.seq_a == s) | (lk.seq_b == s)]
    return " | ".join(f"{(x.seq_b if x.seq_a == s else x.seq_a)[-24:]}: [{x.evidence_level}] {x.evidence}" for x in r.itertuples()) or "singleton (no link evidence)"


mapping["link_evidence"] = mapping.sequence.map(evid)
mapping["v1_split"] = mapping.sequence.map(v1_split)
mapping = mapping.drop(columns=["exif_vs_mtime_max_abs_s"]).sort_values(["session_group", "sequence"])

# ---------------------------------------------------------------- group-level split
gdf = pd.DataFrame([dict(group_id=g["group_id"], volcano=volcano_of(g["sequences"][0]), n_seq=len(g["sequences"]),
                         n_frames=int(S.loc[g["sequences"], "n_frames"].sum())) for g in groups])
N = int(gdf.n_frames.sum()); frac = cfg["split"]["target_fractions"]; splits = ["train", "val", "test"]
site_groups = gdf.groupby("volcano").size()
multi = set(site_groups[site_groups >= 3].index); single = set(site_groups[site_groups == 1].index)
print("[split] session groups:", len(gdf), "| sites with >=3 groups (stratified):", sorted(multi), "| singleton-site (unstratified):", sorted(single))
forced = {r.group_id: "test" for r in gdf.itertuples() if r.volcano in single}


_gmap = {sq: g["group_id"] for g in groups for sq in g["sequences"]}
trip["session_group"] = trip.sequence.map(_gmap); SMALL = 0.002
_agg = trip.groupby("session_group").agg(fg_sum=("fg_ratio", "sum"), n_small=("fg_ratio", lambda x: int(((x > 0) & (x < SMALL)).sum())), n_empty=("fg_ratio", lambda x: int((x == 0).sum())))
gdf = gdf.merge(_agg, left_on="group_id", right_index=True)
fg_sum_a, small_a, empty_a = gdf.fg_sum.values, gdf.n_small.values.astype(float), gdf.n_empty.values.astype(float)
mean_all, small_all, empty_all = fg_sum_a.sum() / N, small_a.sum() / N, empty_a.sum() / N
gid_list = list(gdf.group_id); gi = {g: i for i, g in enumerate(gid_list)}
frames_a = gdf.n_frames.values.astype(float); nseq_a = gdf.n_seq.values.astype(float)
site_ids = {v: np.where(gdf.volcano.values == v)[0] for v in multi}
frac_a = np.array([frac[s] for s in splits])


def cost(a):
    """a: int array (group -> split index). Vectorised; deterministic."""
    fr = np.array([frames_a[a == k].sum() for k in range(3)]); ns = np.array([nseq_a[a == k].sum() for k in range(3)])
    c = np.abs(fr - frac_a * N).sum() / N * 4
    for v, idx in site_ids.items():
        tot = frames_a[idx].sum()
        for k in range(3):
            sel = idx[a[idx] == k]
            c += abs(frames_a[sel].sum() / tot - frac_a[k])
            if len(sel) == 0:
                c += 10
    c += max(0, 6 - ns[1]) * 0.5 + max(0, 6 - ns[2]) * 0.5
    # balance the plume-size distribution across splits (otherwise val/test can differ by 25x in median plume size)
    for k in range(3):
        nk = max(fr[k], 1.0)
        c += 0.5 * abs(fg_sum_a[a == k].sum() / nk - mean_all) / mean_all + 2.0 * abs(small_a[a == k].sum() / nk - small_all) + 1.0 * abs(empty_a[a == k].sum() / nk - empty_all)
    return c


rng = random.Random(cfg["split"]["seed"])
forced_i = {gi[g]: splits.index(s) for g, s in forced.items()}; free = [i for i in range(len(gid_list)) if i not in forced_i]
best, best_c = None, 1e9
for _ in range(cfg["split"]["search"]["restarts"]):
    a = np.zeros(len(gid_list), int)
    for i, k in forced_i.items(): a[i] = k
    for i in free: a[i] = rng.choices(range(3), weights=frac_a)[0]
    c = cost(a)
    for _ in range(cfg["split"]["search"]["iterations"]):
        i = rng.choice(free); old = a[i]; a[i] = rng.randrange(3); c2 = cost(a)
        if c2 <= c: c = c2
        else: a[i] = old
    if c < best_c: best, best_c = a.copy(), c
best = {gid_list[i]: splits[best[i]] for i in range(len(gid_list))}
print(f"[split] best cost {best_c:.4f} (seed {cfg['split']['seed']})")
mapping["split"] = mapping.session_group.map(best)
seq_split = dict(zip(mapping.sequence, mapping.split))
tr = trip.assign(split=trip.sequence.map(seq_split))
assert all(len({seq_split[s] for s in g["sequences"]}) == 1 for g in groups), "a session group was split across splits"

# ---------------------------------------------------------------- write artifacts
for s in splits:
    (OUT / f"{s}_sequences_v2.txt").write_text("\n".join(sorted(mapping[mapping.split == s].sequence)) + "\n", encoding="utf-8")
mapping.to_csv(OUT / "session_group_mapping.csv", index=False)
links[links.linked | (links.visual_dist <= 25)].sort_values(["linked", "visual_dist"], ascending=[False, True]).to_csv(OUT / "session_group_links.csv", index=False)
sens.to_csv(OUT / "grouping_sensitivity.csv", index=False)
v1leak = [dict(group=g["group_id"], sequences=g["sequences"], v1_splits=sorted({v1_split[s] for s in g["sequences"]}))
          for g in groups if len({v1_split[s] for s in g["sequences"]}) > 1]
pd.DataFrame(v1leak).to_csv(OUT / "v1_cross_split_groups.csv", index=False)
splits_json = dict(
    version="v2", unit="session_group", seed=cfg["split"]["seed"], target_fractions=frac,
    splits={s: sorted(mapping[mapping.split == s].sequence) for s in splits},
    session_groups={g["group_id"]: g["sequences"] for g in groups}, group_split=best,
    counts={s: dict(sequences=int((mapping.split == s).sum()), groups=int(mapping[mapping.split == s].session_group.nunique()),
                    frames=int((tr.split == s).sum())) for s in splits},
    unresolved_assumptions=[
        "Sabancaya has no EXIF; its file mtimes are only PLAUSIBLE capture times (no contradicting year, but unverifiable), so sequences within 30 min are linked on time alone (PROBABLE). Sabancaya also contains several camera viewpoints that the metadata does not name; viewpoint is therefore ignored for the time rule (over-merging only).",
        "File times of sequences classed mtime_invalid (Sakurajima 2019/2023, Eyjafjallajokull, A2C3 6a-6c, Sniffer-only 10) are ignored; their grouping rests on name siblings, strict visual closeness and near-duplicate scenes only, so unseen same-session relations may remain.",
        "Cross-session similarity of fixed cameras (same crater, different day) cannot be removed: every site except Eyjafjallajokull appears in train.",
        "The visual descriptor is a coarse median-thumbnail distance; residual near-duplicates across splits are listed by 03_validate.py."])
(OUT / "splits_v2.json").write_text(json.dumps(splits_json, indent=2), encoding="utf-8")

cfg["generated"]["grouping"] = dict(n_groups=len(groups), n_multi_sequence_groups=int(sum(len(g["sequences"]) > 1 for g in groups)), parameters=P0,
                                    time_source_counts=S.time_source.value_counts().to_dict(), sensitivity=sens.to_dict("records"))
cfg["generated"]["split"] = dict(splits=splits_json["splits"], session_groups=splits_json["session_groups"], counts=splits_json["counts"],
                                 artifacts={f.name: sha256_file(f) for f in sorted(OUT.glob("*")) if f.suffix in (".txt", ".json", ".csv")})
save_config(cfg)
print("\n[split] counts:", json.dumps(splits_json["counts"]))
print(mapping.groupby(["split", "volcano"]).agg(seqs=("sequence", "count"), groups=("session_group", "nunique"), frames=("n_frames", "sum")).to_string())
print("\n[v1 leakage] session groups that were split across v1 train/val/test:", len(v1leak))
for r in v1leak:
    print("  ", r["group"], r["v1_splits"], [s[-28:] for s in r["sequences"]])
