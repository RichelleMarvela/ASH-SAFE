import time
import numpy as np
import torch
from config.model_config import THRESHOLD
from src.preprocessing import preprocess, unletterbox


@torch.inference_mode()
def predict(model, info, rgb, device, warmup=False):
    """Run the real model on one RGB uint8 image (original size).
    Returns dict: logits-prob mask at 512 (bool), mask at original size, foreground %, latency (model-only and end-to-end, ms)."""
    t_e2e = time.perf_counter()
    x_np, lb, binfo = preprocess(rgb)
    dev = torch.device(info["device"])
    dtype = torch.float16 if info["compute"] == "FP16" else torch.float32
    x = torch.from_numpy(x_np).to(device=dev, dtype=dtype)
    if warmup:
        model(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits = model(x).float()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    model_ms = (time.perf_counter() - t0) * 1000
    logits = logits.cpu().numpy()[0, 0]
    mask512 = logits >= 0.0                      # sigmoid(z) >= 0.5  <=>  z >= 0  (notebook 05)
    e2e_ms = (time.perf_counter() - t_e2e) * 1000
    valid = np.zeros((512, 512), bool); valid[binfo["top"]:binfo["top"] + binfo["new_height"], binfo["left"]:binfo["left"] + binfo["new_width"]] = True
    mask_orig = unletterbox(mask512, binfo, rgb.shape[:2])
    return dict(logits=logits, mask512=mask512, mask_orig=mask_orig, letterboxed=lb, boxinfo=binfo,
                fg_pct_orig=100.0 * float(mask_orig.mean()), fg_pct_512=100.0 * float(mask512.mean()),
                model_ms=model_ms, e2e_ms=e2e_ms)


def benchmark(model, info, rgb, device, warmup=3, iters=10):
    """Median / P95 model-only latency over `iters` runs on THIS machine (batch 1, 512x512)."""
    for _ in range(warmup):
        predict(model, info, rgb, device)
    ts = np.array([predict(model, info, rgb, device)["model_ms"] for _ in range(iters)])
    return dict(median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)), mean_ms=float(ts.mean()), iters=iters)
