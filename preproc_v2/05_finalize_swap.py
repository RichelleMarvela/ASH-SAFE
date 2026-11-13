"""Step 5 (v2): promote the verified staging output to the live location `preprocessing_output/`.

Nothing is deleted: the live v1 tree is MOVED into preproc_v1_archive/ (after verifying that the earlier archive copy is identical),
the experiment registry / checkpoints / raw dataset are untouched. Refuses to run unless staging validation has no FAIL.

Usage: python -I preproc_v2/05_finalize_swap.py [--yes]
"""
import sys, json, shutil, argparse, datetime
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *


def tree_digest(root):
    root = Path(root)
    return {str(p.relative_to(root)).replace("\\", "/"): (p.stat().st_size, sha256_file(p)) for p in sorted(root.rglob("*")) if p.is_file()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--yes", action="store_true"); a = ap.parse_args()
    cfg = load_config(); P = cfg["paths"]
    live, stage, arch, res = PROJECT_ROOT / P["output_root"], PROJECT_ROOT / P["staging_root"], PROJECT_ROOT / P["archive_dir"], PROJECT_ROOT / P["results_dir"]
    assert stage.exists(), "staging output missing - run 02_run_preprocessing.py first"
    rep = json.loads((res / "validation_report_v2.json").read_text(encoding="utf-8"))
    assert Path(rep["root"]).resolve() == stage.resolve(), "validation report is not for the staging tree - rerun 03_validate.py --root <staging> --write-reports"
    assert rep["overall_status"] != "FAIL", "staging validation has FAIL checks - not finalizing"
    aug = json.loads((res / "augmentation_test_report.json").read_text(encoding="utf-8")); assert aug["n_fail"] == 0, "augmentation tests failed"
    arch_v1 = arch / "preprocessing_output_v1"
    assert arch_v1.exists(), "v1 archive missing"
    print("[finalize] checking that the archive copy equals the live v1 tree (size + sha256 of every file) ...")
    if (live / "metadata" / "train_metadata_v2.csv").exists():
        print("[finalize] live tree already is v2 - nothing to do"); return
    d_live, d_arch = tree_digest(live), tree_digest(arch_v1)
    assert d_live == d_arch, f"archive differs from live v1 tree ({len(d_live)} vs {len(d_arch)} files)"
    print(f"[finalize] archive verified identical: {len(d_live)} files")

    # 1) freeze generated info into the config BEFORE the snapshot is taken
    md = stage / P["metadata_subdir"]
    cfg["generated"]["output"] = dict(
        files={f"{sp}/{sub}": len(list((stage / sp / sub).glob('*.png'))) for sp in ("train", "val", "test") for sub in ("images", "masks", "guidedsam_masks")},
        metadata_sha256={f.name: sha256_file(f) for f in sorted(md.glob("*.csv"))}, staging_validation_status=rep["overall_status"],
        frozen_at=datetime.datetime.now().isoformat(timespec="seconds"))
    save_config(cfg)
    shutil.copy2(PROJECT_ROOT / "preproc_config_v2.json", md / "preproc_config_v2.json")           # frozen snapshot next to the data
    if not a.yes:
        print("[finalize] dry run OK. Re-run with --yes to move the live v1 tree and promote staging."); return

    # 2) move (never delete) the live v1 tree, then promote staging
    moved = arch / "preprocessing_output_v1_replaced_live_copy"
    assert not moved.exists()
    live.rename(moved)
    try:
        stage.rename(live)
    except Exception:
        moved.rename(live); raise                                                                   # roll back
    note = results_note = res / "README_preprocess_v2.md"
    note.write_text("# Preprocessing v2\n\n- live output: `preprocessing_output/` (v2; metadata `*_metadata_v2.csv`)\n- single config: `preproc_config_v2.json` (snapshot in `preprocessing_output/metadata/`)\n"
                    "- v1 (pilot) archive: `preproc_v1_archive/` (v1 output, v1 results, registry copy, v1 code). The v1 scripts/notebook look for `*_metadata.csv` in `preprocessing_output/metadata/` and will fail loudly on v2 data; "
                    "point them at `preproc_v1_archive/preprocessing_output_v1` to re-run v1 evaluations.\n- never evaluate v1 checkpoints on the v2 test split: v1 train sequences overlap v2 val/test.\n", encoding="utf-8")
    sup = PROJECT_ROOT / "results_preprocess" / "README_SUPERSEDED_BY_V2.txt"
    sup.write_text("These v1 split/config files are superseded by preproc_config_v2.json and results_preprocess_v2/. A copy lives in preproc_v1_archive/results_preprocess_v1/.\n", encoding="utf-8")
    print(f"[finalize] DONE. live = {live}; previous live tree moved to {moved}")


if __name__ == "__main__":
    main()
