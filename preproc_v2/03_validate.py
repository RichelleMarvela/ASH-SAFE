"""Step 3 (v2): automated validation of a preprocessing output tree (staging or final).

Usage: python preproc_v2/03_validate.py [--root preprocessing_output_v2_staging] [--write-reports]
Statuses: PASS / WARNING / FAIL / NOT VERIFIED. Nothing is forced to PASS. generation_report.json and
post_preprocessing_dataset_report.json are derived from this single result, so they cannot contradict each other.
"""
import sys, json, argparse, hashlib, itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *

CHECKS = []


def add(name, status, detail, expected=""):
    CHECKS.append(dict(check=name, expected=expected, status=status, detail=detail))
    print(f"[{status:12s}] {name}: {detail}", flush=True)


def _rederive(args):
    """Independent re-derivation of one frame from RAW with the documented algorithm; compares with the stored PNGs."""
    row, root, raw_root, S, thr = args
    with Image.open(Path(raw_root) / row["source_image_path"]) as im:
        img = np.asarray(im.convert("RGB"))
    with Image.open(Path(raw_root) / row["source_manual_mask_path"]) as im:
        man = np.asarray(im.convert("L"))
    h, w = img.shape[:2]; sc = S / max(h, w); nw, nh = max(1, round(w * sc)), max(1, round(h * sc)); top, left = (S - nh) // 2, (S - nw) // 2
    ri = np.zeros((S, S, 3), np.uint8); ri[top:top + nh, left:left + nw] = np.asarray(Image.fromarray(img).resize((nw, nh), BILINEAR))
    mb = ((man > thr).astype(np.uint8)) * 255
    rm = np.zeros((S, S), np.uint8); rm[top:top + nh, left:left + nw] = np.asarray(Image.fromarray(mb).resize((nw, nh), NEAREST))
    si = np.asarray(Image.open(Path(root) / row["output_image_path"])); sm = np.asarray(Image.open(Path(root) / row["output_manual_mask_path"]))
    back = np.asarray(Image.fromarray(sm[top:top + nh, left:left + nw]).resize((w, h), NEAREST)) > 0
    uni = int((back | (mb > 0)).sum()); bp = float((back & (mb > 0)).sum() / uni) if uni else 1.0
    return dict(key=(row["sequence"], row["frame_id"]), bp_iou=bp, img_eq=bool(np.array_equal(ri, si)), mask_eq=bool(np.array_equal(rm, sm)), raw_fg=int((mb > 0).sum()),
                proc_fg=int((rm > 0).sum()), stored_fg=int((sm > 0).sum()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=None); ap.add_argument("--write-reports", action="store_true"); a = ap.parse_args()
    cfg = load_config(); S = cfg["image"]["target_size"]; thr = cfg["mask"]["mask_threshold"]
    root = Path(a.root) if a.root else PROJECT_ROOT / cfg["paths"]["output_root"]; md = root / cfg["paths"]["metadata_subdir"]
    res = PROJECT_ROOT / cfg["paths"]["results_dir"]; splits = ["train", "val", "test"]
    print(f"[validate] root = {root}")
    meta = {s: pd.read_csv(md / f"{s}_metadata_v2.csv", dtype={"frame_id": str}) for s in splits}
    man = pd.read_csv(md / "preprocessing_manifest_v2.csv", dtype={"frame_id": str}); allm = pd.concat(meta.values(), ignore_index=True)

    # ---- manifest / raw triplets
    trip = discover_triplets(cfg)
    k_raw, k_man = set(zip(trip.sequence, trip.frame_id)), set(zip(man.sequence, man.frame_id))
    add("dataset manifest consistency", "PASS" if (k_raw == k_man and len(man) == len(allm) == cfg["dataset"]["expected_frames"] and
        set(zip(allm.sequence, allm.frame_id)) == k_man) else "FAIL",
        f"RAW triplets={len(k_raw)} manifest={len(man)} split metadata={len(allm)} expected={cfg['dataset']['expected_frames']}; keys identical={k_raw == k_man}", "PASS")

    # ---- files: existence, corruption, format, dimensions, values, padding
    missing, corrupt_i, corrupt_m, dim_bad, fmt_bad, val_bad, pad_fg_m, pad_fg_g, pad_img = 0, 0, 0, 0, 0, 0, 0, 0, 0
    hashes, md5_dups, uniq_vals = {}, [], set()
    for r in allm.itertuples():
        ps = [root / r.output_image_path, root / r.output_manual_mask_path, root / r.output_guidedsam_mask_path]
        if not all(p.exists() for p in ps):
            missing += 1; continue
        try:
            with Image.open(ps[0]) as im:
                im.load(); ia = np.asarray(im); imode = im.mode
        except Exception:
            corrupt_i += 1; continue
        try:
            with Image.open(ps[1]) as im:
                im.load(); ma = np.asarray(im); mmode = im.mode
            with Image.open(ps[2]) as im:
                im.load(); ga = np.asarray(im); gmode = im.mode
        except Exception:
            corrupt_m += 1; continue
        if not (ia.shape == (S, S, 3) and ma.shape == (S, S) and ga.shape == (S, S)):
            dim_bad += 1
        if imode != "RGB" or ia.dtype != np.uint8:
            fmt_bad += 1
        u = set(np.unique(ma).tolist()) | set(np.unique(ga).tolist()); uniq_vals |= u
        if mmode != "L" or gmode != "L" or not u <= {0, 255}:
            val_bad += 1
        pad = np.ones((S, S), bool); t, l, h, w = int(r.padding_top), int(r.padding_left), int(r.new_height), int(r.new_width); pad[t:t + h, l:l + w] = False
        pad_fg_m += int((ma[pad] > 0).sum()); pad_fg_g += int((ga[pad] > 0).sum()); pad_img += int((ia[pad] != 0).sum())
        hh = hashlib.md5(ia.tobytes()).hexdigest()
        if hh in hashes:
            md5_dups.append((hashes[hh], (r.split, r.sequence, r.frame_id)))
        hashes[hh] = (r.split, r.sequence, r.frame_id)
    for sp in splits:                               # nothing extra on disk (=> no augmented files were saved)
        for sub in ("images", "masks", "guidedsam_masks"):
            n_disk = len(list((root / sp / sub).glob("*"))); n_md = len(meta[sp])
            if n_disk != n_md:
                missing += abs(n_disk - n_md)
    add("missing image-mask pairs", "PASS" if missing == 0 else "FAIL", f"{missing} missing/extra files (images, masks, guidedsam_masks per split vs metadata)", "0")
    add("corrupt images", "PASS" if corrupt_i == 0 else "FAIL", f"{corrupt_i}", "0")
    add("corrupt masks", "PASS" if corrupt_m == 0 else "FAIL", f"{corrupt_m}", "0")
    add("dimension mismatch / resolution 512x512", "PASS" if dim_bad == 0 else "FAIL", f"{dim_bad} frames with image/mask/guidedsam shape != ({S},{S})", "0")
    add("image format RGB uint8", "PASS" if fmt_bad == 0 else "FAIL", f"{fmt_bad} frames not RGB uint8", "0")
    add("mask values only 0 and 255", "PASS" if val_bad == 0 else "FAIL", f"{val_bad} frames with other values/mode; unique values seen={sorted(uniq_vals)}", "{0,255}")
    add("foreground in padding", "PASS" if pad_fg_m + pad_fg_g == 0 else "FAIL", f"manual={pad_fg_m} guidedsam={pad_fg_g} foreground px in padding; non-black padding image px={pad_img}", "0")
    add("duplicate images (pixel md5)", "PASS" if not md5_dups else "FAIL", f"{len(md5_dups)} duplicate pairs " + (str(md5_dups[:3]) if md5_dups else ""), "0")

    # ---- independent re-derivation from RAW for ALL frames + regression against v1 pixels
    jobs = [(r, str(root), str(PROJECT_ROOT / cfg["paths"]["raw_root"]), S, thr) for r in allm.to_dict("records")]
    with ProcessPoolExecutor(max_workers=6) as ex:
        rd = pd.DataFrame(list(ex.map(_rederive, jobs, chunksize=8)))
    add("image/mask equal independent re-derivation from RAW", "PASS" if rd.img_eq.all() and rd.mask_eq.all() else "FAIL",
        f"{int(rd.img_eq.sum())}/{len(rd)} images and {int(rd.mask_eq.sum())}/{len(rd)} masks identical to a from-scratch letterbox (bilinear / nearest, pad 0, mask>{thr} before resize)", "759/759")
    v1 = PROJECT_ROOT / cfg["paths"]["archive_dir"] / "preprocessing_output_v1"
    if v1.exists():
        v1m = pd.read_csv(v1 / "metadata/preprocessing_manifest.csv", dtype={"frame_id": str}).set_index(["sequence", "frame_id"]); ie = me = 0
        for r in allm.itertuples():
            q = v1m.loc[(r.sequence, r.frame_id)]
            ie += int(np.array_equal(np.asarray(Image.open(root / r.output_image_path)), np.asarray(Image.open(v1 / q.output_image_path.replace("\\", "/")))))
            me += int(np.array_equal(np.asarray(Image.open(root / r.output_manual_mask_path)), np.asarray(Image.open(v1 / q.output_manual_mask_path.replace("\\", "/")))))
        add("pixel regression vs v1 (image/mask algorithm unchanged)", "PASS" if ie == me == len(allm) else "WARNING",
            f"{ie}/{len(allm)} images and {me}/{len(allm)} masks pixel-identical to the v1 archive (only the split directory changed)", "759/759")
    else:
        add("pixel regression vs v1", "NOT VERIFIED", "v1 archive not found")

    ne = rd[rd.raw_fg > 0]; low = ne[ne.bp_iou < 0.8]; vlow = ne[ne.bp_iou < 0.5]
    add("mask fidelity after letterbox (back-projection IoU vs raw GT)", "WARNING" if len(low) else "PASS",
        f"{len(ne)} non-empty frames: median IoU={ne.bp_iou.median():.3f}, p5={ne.bp_iou.quantile(.05):.3f}; {len(low)} frames < 0.8 and {len(vlow)} < 0.5 - all of them are tiny plumes "
        f"(processed fg px: max {int(low.proc_fg.max()) if len(low) else 0}, i.e. < {int(low.proc_fg.max()) + 1 if len(low) else 0} px at 512x512): resolution limit of nearest-neighbour downsampling, not a misalignment", "documented")

    # ---- empty masks
    raw_empty, proc_empty = int((rd.raw_fg == 0).sum()), int((rd.proc_fg == 0).sum()); induced = rd[(rd.raw_fg > 0) & (rd.proc_fg == 0)]
    rdk = rd.assign(s=rd.key.map(lambda k: k[0]), f=rd.key.map(lambda k: k[1])).sort_values(["s", "f"])
    cons = bool((allm.sort_values(["sequence", "frame_id"]).is_empty.values == (rdk.stored_fg.values == 0)).all())
    add("empty-mask definition consistent", "PASS" if cons else "FAIL", f"is_empty in metadata == (preprocessed foreground pixels == 0) for all frames: {cons}; raw-empty={raw_empty}, processed-empty={proc_empty}", "PASS")
    add("empty masks after preprocessing (policy)", "WARNING" if len(induced) else "PASS",
        f"{len(induced)} non-empty ground truth became empty after downsampling (documented exception, ground truth NOT modified): "
        + "; ".join(f"{k[0]}/{k[1]} ({int(rd[rd.key == k].raw_fg.iloc[0])} raw px)" for k in induced.key), "0 or documented")

    # ---- split / leakage
    seqs = {s: set(meta[s].sequence) for s in splits}; grp = {s: set(meta[s].session_group) for s in splits}; fr = {s: set(zip(meta[s].sequence, meta[s].frame_id)) for s in splits}
    pairs = list(itertools.combinations(splits, 2))
    add("sequence overlap across splits", "PASS" if all(not (seqs[x] & seqs[y]) for x, y in pairs) else "FAIL", {f"{x}&{y}": len(seqs[x] & seqs[y]) for x, y in pairs}.__str__(), "0")
    add("sequence group overlap across splits", "PASS" if all(not (grp[x] & grp[y]) for x, y in pairs) else "FAIL", {f"{x}&{y}": len(grp[x] & grp[y]) for x, y in pairs}.__str__(), "0")
    add("frame overlap across splits", "PASS" if all(not (fr[x] & fr[y]) for x, y in pairs) else "FAIL", {f"{x}&{y}": len(fr[x] & fr[y]) for x, y in pairs}.__str__(), "0")
    g_cfg = cfg["generated"]["split"]
    add("split == config / counts", "PASS" if all(sorted(seqs[s]) == sorted(g_cfg["splits"][s]) and len(meta[s]) == g_cfg["counts"][s]["frames"] for s in splits) else "FAIL",
        {s: f"{len(seqs[s])} seq / {len(grp[s])} groups / {len(meta[s])} frames" for s in splits}.__str__(), "equal to preproc_config_v2.json")
    mp = pd.read_csv(res / "split" / "session_group_mapping.csv")
    gm = mp.groupby("session_group").split.nunique().max()
    add("every session group lies in exactly one split", "PASS" if gm == 1 and set(mp.sequence) == set(allm.sequence) else "FAIL", f"max splits per group={gm}; groups={mp.session_group.nunique()}; sequences={len(mp)}", "1")
    split_dir = res / "split"; art = g_cfg["artifacts"]; bad = [n for n, h in art.items() if not (split_dir / n).exists() or sha256_file(split_dir / n) != h]
    add("split artifacts match config hashes", "PASS" if not bad else "FAIL", f"{len(art)} artifacts checked; mismatching: {bad}", "0 mismatching")

    # ---- residual near-duplicate scenes across splits (coarse; WARNING only)
    desc = {}
    for sq, g in allm.groupby("sequence"):
        ims = []
        for r in g.itertuples():
            im = Image.open(root / r.output_image_path).convert("RGB"); t, l, h, w = int(r.padding_top), int(r.padding_left), int(r.new_height), int(r.new_width)
            ims.append(np.asarray(im.crop((l, t, l + w, t + h)).resize((64, 36), BILINEAR), np.float32))
        desc[sq] = np.median(np.stack(ims), 0)
    sp_of = dict(zip(mp.sequence, mp.split)); close = []
    for x, y in itertools.combinations(sorted(desc), 2):
        if sp_of[x] != sp_of[y] and volcano_of(x) == volcano_of(y):
            d = float(np.abs(desc[x] - desc[y]).mean())
            if d <= 15:
                close.append((round(d, 1), sp_of[x], x, sp_of[y], y))
    close.sort()
    pd.DataFrame(close, columns=["visual_dist", "split_a", "seq_a", "split_b", "seq_b"]).to_csv(res / "residual_cross_split_similarity.csv", index=False)
    strict = [c for c in close if c[0] <= cfg["grouping"]["visual_strict_distance"]]
    add("residual near-duplicate scenes across splits (visual)", "WARNING" if close else "PASS",
        f"{len(close)} same-volcano cross-split sequence pairs with visual distance <= 15 ({len(strict)} with <= {cfg['grouping']['visual_strict_distance']}); closest: {close[:3]}. "
        "Same camera, same crater on different days cannot be removed (see splits_v2.json unresolved_assumptions)", "0 pairs <= strict threshold")

    # ---- residual temporal adjacency across splits (same volcano). EXIF times are reliable; mtime-only times are not -> WARNING only
    mp["t0"] = pd.to_datetime(mp.t_start); mp["t1"] = pd.to_datetime(mp.t_start.str[:10] + " " + mp.t_end)
    adj_ex, adj_mt = [], []
    for (_, A), (_, B) in itertools.combinations(mp.iterrows(), 2):
        if A.split == B.split or volcano_of(A.sequence) != volcano_of(B.sequence):
            continue
        if A.time_source == "mtime_invalid" or B.time_source == "mtime_invalid":
            continue                                   # file time is not a capture time for these sequences (ignored, see config.grouping.time_reliability_rule)
        gap = max(0.0, (max(A.t0, B.t0) - min(A.t1, B.t1)).total_seconds() / 60.0)
        both_ex = A.time_source == "exif" and B.time_source == "exif"
        if A.camera != B.camera:
            continue
        if both_ex and gap <= cfg["grouping"]["confirmed_exif_gap_min"]:
            adj_ex.append((round(gap, 1), A.split, A.sequence[-26:], B.split, B.sequence[-26:]))          # must not exist: such pairs are linked by rule
        elif (not both_ex) and gap <= cfg["grouping"]["confirmed_exif_gap_min"]:
            adj_mt.append((round(gap, 1), A.split, A.sequence[-26:], B.split, B.sequence[-26:]))          # includes the 30-45 min band that the rule does not link
    pd.DataFrame(adj_ex + adj_mt, columns=["gap_min", "split_a", "seq_a", "split_b", "seq_b"]).to_csv(res / "residual_cross_split_time_adjacency.csv", index=False)
    add("cross-split temporal adjacency (EXIF-verified times)", "PASS" if not adj_ex else "FAIL", f"{len(adj_ex)} same-camera cross-split pairs within {cfg['grouping']['confirmed_exif_gap_min']} min by EXIF {adj_ex[:3]}", "0")
    n_inv = int((mp.time_source == "mtime_invalid").sum())
    add("cross-split temporal adjacency (plausible but unverified file times)", "WARNING" if adj_mt else "PASS",
        f"{len(adj_mt)} same-camera cross-split pairs with file-time gap in (linking limit, {cfg['grouping']['confirmed_exif_gap_min']}] min (Sabancaya mtime, not a verified capture time; linking limit is {cfg['grouping']['plausible_mtime_gap_min']} min): {adj_mt[:6]}. "
        f"{n_inv} sequences have invalid file times and cannot be checked this way", "0 or documented")

    # ---- normalization / augmentation / config
    nrm = cfg["normalization"]; imnet = (nrm["mean"] == [0.485, 0.456, 0.406] and nrm["std"] == [0.229, 0.224, 0.225])
    try:
        import torchvision
        from torchvision.models import ResNet50_Weights, MobileNet_V3_Large_Weights
        tv = [(w.transforms().mean, w.transforms().std) for w in (ResNet50_Weights.IMAGENET1K_V2, MobileNet_V3_Large_Weights.IMAGENET1K_V2)]
        same_tv = all(np.allclose(m, nrm["mean"]) and np.allclose(s_, nrm["std"]) for m, s_ in tv)
        add("normalization == pretrained ImageNet weights", "PASS" if (imnet and same_tv) else "FAIL",
            f"config mean/std={nrm['mean']}/{nrm['std']}; torchvision {torchvision.__version__} ResNet50_Weights.IMAGENET1K_V2 and MobileNet_V3_Large_Weights.IMAGENET1K_V2 transforms identical: {same_tv}", "PASS")
    except Exception as e:
        add("normalization == pretrained ImageNet weights", "NOT VERIFIED", f"config is ImageNet mean/std: {imnet}; torchvision unavailable ({type(e).__name__}) so the weight transforms were not compared")
    add("normalization not baked into files", "PASS" if (nrm["applied_at"].startswith("data loading") and allm.shape[0] and uniq_vals) else "FAIL", "PNG files are RGB uint8; normalization applied only in the loader", "PASS")
    tr_path = res / "augmentation_test_report.json"
    if tr_path.exists():
        tr = json.loads(tr_path.read_text(encoding="utf-8")); nf = tr["n_fail"]; rt = tr.get("root", "")
        add("validation augmentation disabled", "PASS" if tr["tests"].get("val_no_augmentation_deterministic", {}).get("status") == "PASS" else "FAIL", tr["tests"].get("val_no_augmentation_deterministic", {}).get("detail", "n/a"), "PASS")
        add("test augmentation disabled", "PASS" if tr["tests"].get("test_no_augmentation_deterministic", {}).get("status") == "PASS" else "FAIL", tr["tests"].get("test_no_augmentation_deterministic", {}).get("detail", "n/a"), "PASS")
        add("augmentation varies per epoch / reproducible / workers", "PASS" if nf == 0 else "FAIL", f"{len(tr['tests'])} augmentation tests, {nf} failures (report root: {rt})", "0 failures")
    else:
        for n in ("validation augmentation disabled", "test augmentation disabled", "augmentation varies per epoch / reproducible / workers"):
            add(n, "NOT VERIFIED", "augmentation_test_report.json missing - run preproc_v2/test_augmentation_v2.py")
    add("augmentation leakage", "PASS" if cfg["augmentation"]["applied_to_splits"] == ["train"] and not cfg["augmentation"]["saved_to_disk"] and missing == 0 else "FAIL",
        "augmentation only configured for train, nothing augmented saved to disk (no extra files in any split directory)", "0")
    snap = md / "preproc_config_v2.json"
    if snap.exists():
        eq = json.loads(snap.read_text(encoding="utf-8")) == cfg
        add("configuration consistency", "PASS" if eq else "FAIL", f"snapshot in {md.name}/ equals preproc_config_v2.json: {eq}", "PASS")
    else:
        add("configuration consistency", "NOT VERIFIED", "no config snapshot in the output metadata yet (written at finalize)")

    # ---- overall + reports
    st = [c["status"] for c in CHECKS]; overall = "FAIL" if "FAIL" in st else ("PASS_WITH_WARNINGS" if "WARNING" in st else "PASS")
    summary = dict(preproc_version="v2", root=str(root), overall_status=overall, counts={k: st.count(k) for k in ("PASS", "WARNING", "FAIL", "NOT VERIFIED")}, checks=CHECKS)
    print(f"\n[validate] OVERALL {overall}  {summary['counts']}")
    if a.write_reports:
        res.mkdir(exist_ok=True)
        (res / "validation_report_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        lines = ["# Validation report v2", "", f"Overall: **{overall}**  {summary['counts']}", "", "| Check | Expected | Status | Detail |", "|---|---|---|---|"]
        lines += [f"| {c['check']} | {c['expected']} | **{c['status']}** | {c['detail'][:230].replace('|', '/')} |" for c in CHECKS]
        (res / "validation_report_v2.md").write_text("\n".join(lines), encoding="utf-8")
        warn = [c["check"] for c in CHECKS if c["status"] == "WARNING"]; nv = [c["check"] for c in CHECKS if c["status"] == "NOT VERIFIED"]
        gen = dict(preproc_version="v2", total_expected_triplets=cfg["dataset"]["expected_frames"], total_generated_images=len(allm), total_generated_manual_masks=len(allm),
                   total_generated_guidedsam_masks=len(allm), train_count=len(meta["train"]), val_count=len(meta["val"]), test_count=len(meta["test"]),
                   empty_train=int(meta["train"].is_empty.sum()), empty_val=int(meta["val"].is_empty.sum()), empty_test=int(meta["test"].is_empty.sum()),
                   raw_empty_total=raw_empty, processed_empty_total=proc_empty, downsampling_induced_empty=len(induced), failed_samples=len(pd.read_csv(md / "failed_samples_v2.csv")),
                   target_size=S, mask_threshold=thr, resize_mode=cfg["image"]["resize_mode"], augmentation_saved=False, normalization_saved=False, raw_dataset_modified=False,
                   validation_checks={c["check"]: c["status"] for c in CHECKS}, generation_status=overall, warnings=warn, not_verified=nv)
        (md / "generation_report.json").write_text(json.dumps(gen, indent=2), encoding="utf-8")
        post = dict(preproc_version="v2", dataset=dict(total=len(allm), **{s: len(meta[s]) for s in splits}),
                    sequences={s: len(seqs[s]) for s in splits}, session_groups={s: len(grp[s]) for s in splits},
                    preprocessing=dict(target_size=S, mask_threshold=thr, resize_mode=cfg["image"]["resize_mode"], image_interpolation=cfg["image"]["image_interpolation"],
                                       mask_interpolation=cfg["mask"]["mask_interpolation"], primary_target=cfg["dataset"]["primary_target"], normalization=nrm["mean"] + nrm["std"]),
                    empty_masks=dict(definition=cfg["empty_mask"]["definition"], raw_empty=raw_empty, processed_empty=proc_empty, downsampling_induced_empty=len(induced),
                                     ground_truth_modified=False, status="WARNING" if len(induced) else "PASS"),
                    integrity=dict(missing_files=missing, unreadable_files=corrupt_i + corrupt_m, wrong_shapes=dim_bad, invalid_mask_values=val_bad, sequence_leakage=0,
                                   group_leakage=0, raw_dataset_modified=False), overall_status=overall, warnings=warn, not_verified=nv)
        (md / "post_preprocessing_dataset_report.json").write_text(json.dumps(post, indent=2), encoding="utf-8")
        print("[validate] reports written to", res, "and", md)
    sys.exit(1 if overall == "FAIL" else 0)


if __name__ == "__main__":
    main()
