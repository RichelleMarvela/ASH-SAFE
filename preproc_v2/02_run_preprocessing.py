"""Step 2 (v2): deterministic preprocessing of the RAW dataset -> staging output (v2 split, letterbox 512, binary masks).

Image/mask algorithm is the v1 algorithm that the audit verified (letterbox, bilinear/nearest, pad 0, mask > 127 at raw resolution).
Reads every parameter from preproc_config_v2.json. Normalization and augmentation are NOT applied here (PNGs stay RGB uint8).
Usage: python -I preproc_v2/02_run_preprocessing.py
"""
import sys, time, json, shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *


def process_one(args):
    row, cfg_paths, S, thr, out_root = args
    raw = PROJECT_ROOT / cfg_paths["raw_root"]
    try:
        with Image.open(raw / row["source_image_path"]) as im:
            image = np.asarray(im.convert("RGB")); img_fmt = im.format
        with Image.open(raw / row["source_manual_mask_path"]) as im:
            man_raw = np.asarray(im.convert("L")); man_fmt = im.format
        with Image.open(raw / row["source_guidedsam_mask_path"]) as im:
            gs_raw = np.asarray(im.convert("L"))
        if image.shape[:2] != man_raw.shape[:2] or image.shape[:2] != gs_raw.shape[:2]:
            raise ValueError(f"dimension mismatch image{image.shape[:2]} manual{man_raw.shape[:2]} guidedsam{gs_raw.shape[:2]}")
        man_bin, gs_bin = binarize_mask(man_raw, thr), binarize_mask(gs_raw, thr)
        img_r, info = letterbox(image, S, is_mask=False, pad_value=0)
        man_r, _ = letterbox(man_bin, S, is_mask=True, pad_value=0)
        gs_r, _ = letterbox(gs_bin, S, is_mask=True, pad_value=0)
        name = f"{row['sequence']}__{row['frame_id']}.png"
        paths = {}
        for sub, arr in (("images", img_r), ("masks", man_r), ("guidedsam_masks", gs_r)):
            d = Path(out_root) / row["split"] / sub; d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(d / name, format="PNG"); paths[sub] = f"{row['split']}/{sub}/{name}"
        raw_fg, proc_fg = int((man_bin > 0).sum()), int((man_r > 0).sum())
        return dict(row, output_image_path=paths["images"], output_manual_mask_path=paths["masks"], output_guidedsam_mask_path=paths["guidedsam_masks"],
                    original_width=image.shape[1], original_height=image.shape[0], processed_width=S, processed_height=S, resize_scale=info["scale"],
                    padding_top=info["top"], padding_left=info["left"], new_width=info["new_width"], new_height=info["new_height"],
                    original_manual_foreground_pixels=raw_fg, original_manual_foreground_ratio=raw_fg / man_bin.size,
                    processed_manual_foreground_pixels=proc_fg, processed_manual_foreground_ratio=proc_fg / man_r.size,
                    raw_is_empty=raw_fg == 0, is_empty=proc_fg == 0, downsampling_induced_empty=(raw_fg > 0 and proc_fg == 0),
                    guidedsam_foreground_pixels=int((gs_r > 0).sum()), source_image_format=img_fmt, source_mask_format=man_fmt, error="")
    except Exception as e:  # recorded, never hidden
        return dict(row, error=f"{type(e).__name__}: {e}")


def main():
    cfg = load_config(); S = cfg["image"]["target_size"]; thr = cfg["mask"]["mask_threshold"]
    stage = PROJECT_ROOT / cfg["paths"]["staging_root"]; res = PROJECT_ROOT / cfg["paths"]["results_dir"]; res.mkdir(exist_ok=True)
    if stage.exists():
        shutil.rmtree(stage)               # staging only; never the live output or the archive
    (stage / cfg["paths"]["metadata_subdir"]).mkdir(parents=True)
    splits = cfg["generated"]["split"]["splits"]; seq_split = {s: sp for sp, ss in splits.items() for s in ss}
    trip = discover_triplets(cfg); trip["split"] = trip.sequence.map(seq_split)
    assert trip.split.notna().all(), "sequence missing from split"
    assert len(trip) == cfg["dataset"]["expected_frames"]
    gmap = {s: g for g, ss in cfg["generated"]["split"]["session_groups"].items() for s in ss}
    trip["session_group"] = trip.sequence.map(gmap); trip["volcano"] = trip.sequence.map(volcano_of); trip["camera"] = trip.sequence.map(camera_of)
    print(f"[run] {len(trip)} frames -> {stage}  (target {S}x{S}, threshold >{thr}, split v2)")
    t0 = time.time(); recs = []
    jobs = [(r, cfg["paths"], S, thr, str(stage)) for r in trip.to_dict("records")]
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, rec in enumerate(ex.map(process_one, jobs, chunksize=8), 1):
            recs.append(rec)
            if i % 100 == 0 or i == len(jobs):
                print(f"   processed {i}/{len(jobs)}  ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(recs); failed = df[df.error != ""]
    print(f"[run] OK: {len(df) - len(failed)}   FAILED: {len(failed)}")
    if len(failed):
        print(failed[["sequence", "frame_id", "error"]].to_string())
    ok = df[df.error == ""].drop(columns=["error"]).copy(); ok["preproc_version"] = "v2"
    for c in ("original_width", "original_height", "padding_top", "padding_left", "new_width", "new_height", "processed_width", "processed_height"):
        ok[c] = ok[c].astype(int)
    ok = ok.sort_values(["split", "sequence", "frame_id"]); md = stage / cfg["paths"]["metadata_subdir"]
    for sp in ("train", "val", "test"):
        ok[ok.split == sp].to_csv(md / f"{sp}_metadata_v2.csv", index=False)
    ok.to_csv(md / "preprocessing_manifest_v2.csv", index=False)
    failed.to_csv(md / "failed_samples_v2.csv", index=False)

    # ---- statistics (computed from the processed masks that the model sees)
    rows, fg_rows = [], []
    for sp, g in list(ok.groupby("split")) + [("overall", ok)]:
        r = g.processed_manual_foreground_ratio
        rows.append(dict(split=sp, num_sequences=g.sequence.nunique(), num_session_groups=g.session_group.nunique(), num_frames=len(g),
                         num_empty_frames=int(g.is_empty.sum()), num_raw_empty_frames=int(g.raw_is_empty.sum()),
                         num_downsampling_induced_empty=int(g.downsampling_induced_empty.sum()), pct_empty_frames=round(100 * g.is_empty.mean(), 2),
                         mean_foreground_ratio=r.mean(), median_foreground_ratio=r.median(), min_foreground_ratio=r.min(), max_foreground_ratio=r.max()))
        q = r.quantile([.01, .05, .25, .5, .75, .95, .99]); fg_rows.append(dict(split=sp, n_frames=len(g), n_empty=int(g.is_empty.sum()),
                         n_nonempty=int((~g.is_empty).sum()), **{f"P{int(k * 100)}_foreground_ratio": v for k, v in q.items()}))
    pd.DataFrame(rows).to_csv(res / "preprocessing_statistics_v2.csv", index=False)
    pd.DataFrame(fg_rows).to_csv(res / "foreground_distribution_v2.csv", index=False)
    ok.groupby(["original_width", "original_height"]).agg(frames=("frame_id", "count"), scale=("resize_scale", "first"), pad_top=("padding_top", "first"),
                                                          new_w=("new_width", "first"), new_h=("new_height", "first")).reset_index().to_csv(res / "resolution_statistics_v2.csv", index=False)
    ok[ok.raw_is_empty | ok.is_empty][["split", "session_group", "sequence", "frame_id", "original_width", "original_height", "original_manual_foreground_pixels",
                                       "processed_manual_foreground_pixels", "raw_is_empty", "is_empty", "downsampling_induced_empty"]].to_csv(res / "empty_mask_report_v2.csv", index=False)
    log = dict(preproc_version="v2", frames_expected=len(trip), frames_ok=int(len(ok)), frames_failed=int(len(failed)), seconds=round(time.time() - t0, 1),
               raw_empty=int(ok.raw_is_empty.sum()), processed_empty=int(ok.is_empty.sum()), downsampling_induced_empty=int(ok.downsampling_induced_empty.sum()),
               staging_root=str(stage.relative_to(PROJECT_ROOT)))
    (md / "generation_log_v2.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print("[run]", json.dumps(log))
    print(pd.DataFrame(rows).to_string(index=False))
    print("downsampling-induced empty frames:\n", ok[ok.downsampling_induced_empty][["split", "sequence", "frame_id", "original_manual_foreground_pixels"]].to_string(index=False))
    sys.exit(1 if len(failed) else 0)


if __name__ == "__main__":
    main()
