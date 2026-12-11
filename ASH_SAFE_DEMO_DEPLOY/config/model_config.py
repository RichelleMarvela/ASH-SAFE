"""Model / checkpoint registry for the ASH-SAFE demo.

Every entry points at a file that EXISTS in the research project (nothing is copied, nothing is retrained).
Seeds are the best-validation-seed checkpoints that notebook 05 itself used for compression (T1 s42, E2 s44, K1 s44,
K2 s43, K3 s44, K3b s42). Entries whose file is missing are reported as unavailable in the UI, never faked.
"""
from pathlib import Path

DEMO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEMO_ROOT.parent
RESULTS = PROJECT_ROOT / "results" / "final_evaluation"
EXPERIMENTS = PROJECT_ROOT / "experiments"
PREPROC_OUT = PROJECT_ROOT / "preprocessing_output"
RAW_DATASET = PROJECT_ROOT / "GuidedSAM-Plume_Dataset"
IMG_SIZE = 512
THRESHOLD = 0.5           # sigmoid >= 0.5  <=>  logit >= 0  (EVAL_THRESHOLD in notebook 04)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# arm id -> (label, arch_id, exp_id, short description of the training signal)
ARMS = {
    "T1":   ("Teacher (T1)",                     "unet_resnet50", "T1_s42",     "L_seg  (U-Net + ResNet50)"),
    "E2":   ("Student baseline (E2)",            "unet_mnv3",     "E2_s44",     "L_seg  (U-Net + MobileNetV3-Large)"),
    "K1":   ("Student + Standard KD (K1)",       "unet_mnv3",     "K1_E2_s44",  "L_seg + 0.5 L_KD"),
    "K2":   ("Student + Boundary-Aware KD (K2)", "unet_mnv3",     "K2_E2_s43",  "L_seg + 0.5 L_KD + 0.25 L_b,T + 0.25 L_b,G"),
    "K3":   ("Student + GT boundary (K3)",       "unet_mnv3",     "K3_E2_s44",  "L_seg + 0.25 L_b,G   (validation-selected final model)"),
    "K3b":  ("Student + KD + GT boundary (K3b)", "unet_mnv3",     "K3b_E2_s42", "L_seg + 0.5 L_KD + 0.25 L_b,G  (exploratory)"),
}
_FP32_DIR = {"T1": "teacher", "E2": "student"}
_CE = RESULTS / "compression_extra"
_FP16_PATH = {  # FP16 / default-INT8 artifacts exist only for the Students (notebook 05 + derived runners)
    "K3":  RESULTS / "compression",
    "E2":  _CE / "E2" / "compression",
    "K1":  _CE / "K1_E2" / "compression",
    "K2":  _CE / "K2_E2" / "compression",
    "K3b": _CE / "K3b_E2" / "compression",
}
_HYBRID_SPEC = {"T1": "T1_s42", "E2": "E2_s44", "K1": "K1_E2_s44", "K2": "K2_E2_s43", "K3": "K3_E2_s44", "K3b": "K3b_E2_s42"}


def _fp32_path(arm):
    exp = ARMS[arm][2]
    sub = "teacher" if arm == "T1" else "student" if arm == "E2" else "knowledge_distillation"
    return EXPERIMENTS / sub / exp / "best_checkpoint.pth"


def build_registry():
    """-> dict model_key -> spec. model_key = '<arm>|<precision>' with precision in fp32 / fp16 / int8_full / int8_decoder."""
    reg = {}
    for arm, (label, arch, exp, signal) in ARMS.items():
        base = dict(arm=arm, label=label, arch_id=arch, exp_id=exp, training_signal=signal,
                    role="teacher" if arm == "T1" else "student")
        reg[f"{arm}|fp32"] = dict(base, precision="FP32", kind="fp32_ckpt", path=_fp32_path(arm), note="Original training checkpoint (full FP32).")
        if arm in _FP16_PATH:
            reg[f"{arm}|fp16"] = dict(base, precision="FP16 (stored weights)", kind="fp16_state", path=_FP16_PATH[arm] / "model_fp16_weights.pth",
                                      note="Notebook-05 FP16 weight file. Runs in FP16 on CUDA; on CPU the weights are up-cast to FP32 for compute.")
            reg[f"{arm}|int8_full"] = dict(base, precision="INT8 default (FX static PTQ)", kind="int8_full", path=_FP16_PATH[arm] / "model_int8_weights.pth",
                                           note="Notebook-05 default INT8. Converted fine but ACCURACY COLLAPSED in the official evaluation (test Dice 0.07-0.33).")
        hy = RESULTS / "compression_int8_hybrid" / f"{_HYBRID_SPEC[arm]}_int8_decoder_only.pth"
        reg[f"{arm}|int8_decoder"] = dict(base, precision="INT8 decoder-only (encoder FP32)", kind="int8_decoder", path=hy,
                                          note="Extra variant added after the default INT8 failure; MobileNetV3/ResNet encoder stays FP32. CPU only (fbgemm).")
    return reg


# Cloud version: only these variants are offered. Each file is an asset of the GitHub Release (see src/weights.py).
ASSETS = {
    "T1|fp32": "T1_s42_fp32.pth",
    "E2|fp32": "E2_s44_fp32.pth",
    "K1|fp32": "K1_E2_s44_fp32.pth",
    "K2|fp32": "K2_E2_s43_fp32.pth",
    "K3|fp32": "K3_E2_s44_fp32.pth",
    "K3b|fp32": "K3b_E2_s42_fp32.pth",
    "K3b|fp16": "K3b_E2_s42_fp16.pth",
    "K3b|int8_full": "K3b_E2_s42_int8_full.pth",
    "K3b|int8_decoder": "K3b_E2_s42_int8_decoder.pth",
}
WEIGHTS_DIR = DEMO_ROOT / "weights_cache"
_ALL = build_registry()
REGISTRY = {k: dict(_ALL[k], asset=a, path=WEIGHTS_DIR / a) for k, a in ASSETS.items()}
DEFAULT_MODEL = "K3b|fp32"   # presentation default (KD + GT boundary: best Student test Dice). Validation-selected final model remains K3.
