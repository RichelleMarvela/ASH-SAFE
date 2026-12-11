"""Evaluation helpers.

1. extract_boundary / frame_metrics: copied VERBATIM from notebook 04 (cell 10) - used only for the LIVE single-frame
   score shown next to a GuidedSAM-Plume sample (512x512 letterboxed space, tolerance 2 px). A single frame is an
   illustration, NOT a replacement for the official test-set numbers.
2. Loaders for the OFFICIAL result files in results/ (read as-is, never recomputed).
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from config.model_config import RESULTS, PROJECT_ROOT

BOUNDARY_TOLERANCE_PX = 2   # README sec. 3.6: "2 pixel tolerance"


def extract_boundary(x, kernel_size=3):
    """B(x) = dilation(x) - erosion(x) via max/min pooling; differentiable, so it works on probabilities and on binary masks."""
    pad = kernel_size // 2
    return (F.max_pool2d(x, kernel_size, 1, pad) - (-F.max_pool2d(-x, kernel_size, 1, pad))).clamp(0, 1)


METRIC_COLS = ["dice", "iou", "precision", "recall", "f1", "bf1"]


def frame_metrics(pred, gt, tol=None):
    """pred, gt: float tensors [B,1,H,W] with values in {0,1}. Returns dict of 1-D float tensors (NaN where undefined, see protocol table)."""
    tol = BOUNDARY_TOLERANCE_PX if tol is None else tol
    B = pred.shape[0]; p = pred.reshape(B, -1).float(); g = gt.reshape(B, -1).float()
    tp = (p * g).sum(1); ps = p.sum(1); gs = g.sum(1); nonempty = gs > 0
    zero = torch.zeros_like(tp)
    dice = 2 * tp / (ps + gs).clamp(min=1); iou = tp / (ps + gs - tp).clamp(min=1)
    prec = torch.where(ps > 0, tp / ps.clamp(min=1), zero); rec = tp / gs.clamp(min=1)
    pb, gb = extract_boundary(pred.float()), extract_boundary(gt.float()); k = 2 * tol + 1
    pbd, gbd = F.max_pool2d(pb, k, 1, tol).reshape(B, -1), F.max_pool2d(gb, k, 1, tol).reshape(B, -1)
    pbf, gbf = pb.reshape(B, -1), gb.reshape(B, -1)
    bprec = torch.where(pbf.sum(1) > 0, (pbf * gbd).sum(1) / pbf.sum(1).clamp(min=1), zero)
    brec = torch.where(gbf.sum(1) > 0, (gbf * pbd).sum(1) / gbf.sum(1).clamp(min=1), zero)
    bf1 = torch.where(bprec + brec > 0, 2 * bprec * brec / (bprec + brec).clamp(min=1e-12), zero)
    nan = torch.full_like(tp, float("nan"))
    out = {"dice": dice, "iou": iou, "precision": prec, "recall": rec, "f1": dice.clone(), "bf1": bf1}
    out = {k_: torch.where(nonempty, v, nan) for k_, v in out.items()}                 # undefined (NaN) on empty GT
    out["is_empty_gt"] = (~nonempty).float(); out["pred_fg_px"] = ps; out["pred_fg_frac"] = ps / p.shape[1]; out["gt_fg_px"] = gs
    return out




def live_frame_scores(pred_mask512, gt_mask512):
    """bool/uint8 512x512 arrays -> dict of floats (NaN when GT is empty, as in the protocol)."""
    p = torch.from_numpy(np.asarray(pred_mask512, np.float32))[None, None]
    g = torch.from_numpy(np.asarray(gt_mask512, np.float32))[None, None]
    m = frame_metrics(p, g)
    return {k: float(v[0]) for k, v in m.items()}


# ----------------------------------------------------------------------------------------------- official result files
def _csv(rel):
    p = RESULTS / rel
    return pd.read_csv(p) if p.exists() else None


def official_test_table():
    return _csv("metrics/final_comparison_table.csv")


def official_macro():
    return _csv("metrics/macro_averages_test.csv")


def official_per_volcano():
    return _csv("metrics/per_volcano_metrics_test.csv")


def official_paired():
    return _csv("metrics/paired_differences_test.csv")


def official_validation():
    p = PROJECT_ROOT / "results" / "training_analysis" / "aggregate_by_experiment.csv"
    return pd.read_csv(p) if p.exists() else None


def official_int8_decoder():
    p = RESULTS / "compression_int8_hybrid" / "int8_decoder_only_results.json"
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else None


def official_benchmarks():
    return _csv("benchmarks/benchmark_final_model.csv"), _csv("benchmarks/architecture_latency_fp32.csv"), _csv("benchmarks/device_info.csv")


def official_compression_k3():
    return _csv("compression/compression_comparison.csv")


def per_frame_official(exp_id):
    """Per-frame test metrics saved by notebook 05 for one checkpoint (used for consistency checks)."""
    sub = {"E2_s": "E2_s"}.get(exp_id, exp_id)
    return _csv(f"metrics/test_frames_{exp_id}.csv")
