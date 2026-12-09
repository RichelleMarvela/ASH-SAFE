"""Executable validation. Run from ASH_SAFE_DEMO/:  python tests/test_consistency.py   (prints PASS/FAIL per check)."""
import sys, warnings, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
import numpy as np, torch
from PIL import Image
from config.model_config import REGISTRY, PREPROC_OUT
from src.model_loader import load_model, available, CheckpointError
from src.inference import predict
from src.preprocessing import preprocess, letterbox, load_rgb
from src.datasets import research_samples, load_research_sample
from src.evaluation import live_frame_scores, per_frame_official

R = []
def check(name, ok, detail=""):
    R.append(ok); print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

dev = torch.device("cpu")
df = research_samples("test")
# 1. every registered checkpoint loads
for k in REGISTRY:
    if not available(k): check(f"load {k}", False, "file missing"); continue
    try: load_model(k, dev); check(f"load {k}", True)
    except Exception as e: check(f"load {k}", False, str(e)[:120])

# 2. preprocessing == notebook 03 output: raw frame -> letterbox == stored PNG (pixel-identical)
diffs = []
for _, row in df.iloc[::12].iterrows():
    rgb, gt, _, note = load_research_sample(row)
    lb, _ = letterbox(rgb)
    stored = np.asarray(Image.open(PREPROC_OUT / row["output_image_path"]).convert("RGB"))
    diffs.append(int(np.abs(lb.astype(int) - stored.astype(int)).max()))
check("letterbox(raw) identical to notebook-03 PNG", max(diffs) == 0, f"max abs diff {max(diffs)} over {len(diffs)} frames ({note})")

# 3. app prediction vs the per-frame numbers saved by the notebook run (full test split, K3 s44 and T1 s42)
for key, exp in (("K3|fp32", "K3_E2_s44"), ("T1|fp32", "T1_s42")):
    model, info = load_model(key, dev); ref = per_frame_official(exp).set_index(["sequence", "frame_id"])
    ref.index = ref.index.set_levels(ref.index.levels[1].astype(str), level=1) if False else ref.index
    d = []
    sub = df.iloc[::4]
    for _, row in sub.iterrows():
        rgb, gt, empty, _ = load_research_sample(row)
        out = predict(model, info, rgb, dev)
        assert out["mask512"].shape == (512, 512) and out["mask_orig"].shape == rgb.shape[:2]
        s = live_frame_scores(out["mask512"], gt)
        r = ref[(ref.index.get_level_values(0) == row["sequence"]) & (ref.index.get_level_values(1).astype(str).str.zfill(5) == str(row["frame_id"]).zfill(5))]
        if empty or r.empty: 
            if not r.empty: d.append(abs(s["pred_fg_px"] - float(r.pred_fg_px.iloc[0])))
            continue
        d.append(abs(s["dice"] - float(r.dice.iloc[0])))
    check(f"{key}: app per-frame Dice / FP-pixels match notebook CSV ({exp})", max(d) < 1e-2, f"max |diff| {max(d):.2e} over {len(d)} frames; tolerance 1e-2 = threshold-pixel flips from CPU-vs-CUDA numerics (CPU torch {torch.__version__} vs notebook CUDA 2.5.1)")

# 4. teacher and student are different models producing different outputs
rgb, gt, *_ = load_research_sample(df.iloc[30])
mt, it = load_model("T1|fp32", dev); ms, is_ = load_model("K3|fp32", dev)
pt, ps = predict(mt, it, rgb, dev), predict(ms, is_, rgb, dev)
check("teacher/student: different parameter counts and different logits", it["params"] != is_["params"] and not np.allclose(pt["logits"], ps["logits"]), f"{it['params']:,} vs {is_['params']:,}")

# 5. latency measurement sane
check("latency measured > 0 and e2e >= model-only", ps["model_ms"] > 0 and ps["e2e_ms"] >= ps["model_ms"], f"model {ps['model_ms']:.0f} ms, e2e {ps['e2e_ms']:.0f} ms")

# 6. invalid inputs
try: load_rgb(io.BytesIO(b"not an image")); check("invalid upload rejected", False)
except ValueError: check("invalid upload rejected with ValueError", True)
try:
    from config import model_config as mc
    spec = dict(mc.REGISTRY["K3|fp32"]); mc.REGISTRY["X|fp32"] = dict(spec, path=Path("nope.pth"))
    load_model("X|fp32", dev); check("missing checkpoint raises", False)
except FileNotFoundError: check("missing checkpoint raises FileNotFoundError", True)
finally: mc.REGISTRY.pop("X|fp32", None)

# 7. odd-shaped / grayscale / RGBA uploads still work
for mode, size in (("L", (300, 200)), ("RGBA", (1000, 400)), ("RGB", (64, 900))):
    b = io.BytesIO(); Image.fromarray(np.random.randint(0, 255, size[::-1] + ((4,) if mode == "RGBA" else ()), np.uint8)).save(b, "PNG"); b.seek(0)
    o = predict(ms, is_, load_rgb(b), dev); check(f"{mode} {size} upload -> mask at original size", o["mask_orig"].shape == size[::-1])

print(f"\n{sum(R)}/{len(R)} checks passed"); sys.exit(0 if all(R) else 1)
