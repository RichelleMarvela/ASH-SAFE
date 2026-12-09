"""Checkpoint loading for every variant that really exists on disk. Loading is cached by the caller (Streamlit cache_resource)."""
import torch
from config.model_config import REGISTRY, IMG_SIZE
from src.model_arch import build_arch, HandcraftedFeatures
from src.utils import file_size_mb


class CheckpointError(RuntimeError):
    pass


def available(key):
    return key in REGISTRY and REGISTRY[key]["path"].exists()


def _count(model):
    return sum(p.numel() for p in model.parameters())


def _load_fp32(spec):
    payload = torch.load(spec["path"], map_location="cpu", weights_only=True)
    if payload.get("ashsafe_ckpt_format") != 2:
        raise CheckpointError("Not an ASH-SAFE V2 checkpoint")
    if payload["arch_id"] != spec["arch_id"]:
        raise CheckpointError(f"arch mismatch {payload['arch_id']} vs {spec['arch_id']}")
    m = build_arch(spec["arch_id"], pretrained=False)
    m.load_state_dict(payload["model_state_dict"], strict=True)
    meta = {k: payload[k] for k in ("exp_id", "seed", "epoch", "best_val_dice", "preproc_version", "arch_fingerprint")}
    return m, meta


def _quantised_skeleton(spec, decoder_only):
    """Rebuild the FX-quantised graph exactly as notebook 05 did (fbgemm), then load the saved quantised state_dict."""
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
    from torch.ao.quantization.fx.custom_config import PrepareCustomConfig
    torch.backends.quantized.engine = "fbgemm"
    m = build_arch(spec["arch_id"], pretrained=False).eval()
    mapping = get_default_qconfig_mapping("fbgemm")
    if decoder_only:
        mapping = mapping.set_module_name("encoder", None)
    prep = prepare_fx(m, mapping, (torch.randn(1, 3, IMG_SIZE, IMG_SIZE),),
                      prepare_custom_config=PrepareCustomConfig().set_non_traceable_module_classes([HandcraftedFeatures]))
    q = convert_fx(prep).eval()
    q.load_state_dict(torch.load(spec["path"], map_location="cpu", weights_only=True), strict=True)
    return q


def load_model(key, device):
    """-> (model, info dict). Raises CheckpointError / FileNotFoundError with a readable message."""
    if key not in REGISTRY:
        raise CheckpointError(f"Unknown model '{key}'")
    spec = REGISTRY[key]
    if not spec["path"].exists():
        raise FileNotFoundError(f"Checkpoint missing: {spec['path']}")
    kind = spec["kind"]
    info = dict(spec={k: v for k, v in spec.items() if k != "path"}, file=str(spec["path"]), file_size_mb=file_size_mb(spec["path"]))
    compute = "FP32"
    try:
        if kind == "fp32_ckpt":
            model, meta = _load_fp32(spec); info["meta"] = meta
            model = model.to(device).eval()
        elif kind == "fp16_state":
            model = build_arch(spec["arch_id"], pretrained=False)
            sd = torch.load(spec["path"], map_location="cpu", weights_only=True)
            if device.type == "cuda":
                model = model.half(); model.load_state_dict(sd, strict=True); model = model.to(device).eval(); compute = "FP16"
            else:   # CPU: stored FP16 values, FP32 arithmetic (same values the FP16 model holds)
                model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}, strict=True); model = model.eval()
                compute = "FP32 compute on FP16-stored weights (CPU)"
        elif kind in ("int8_full", "int8_decoder"):
            model = _quantised_skeleton(spec, decoder_only=(kind == "int8_decoder")); compute = "INT8 (fbgemm, CPU)"
        else:
            raise CheckpointError(f"unknown kind {kind}")
    except (FileNotFoundError, CheckpointError):
        raise
    except Exception as e:
        raise CheckpointError(f"Failed to load {key}: {type(e).__name__}: {str(e)[:300]}") from e
    for p in model.parameters():
        p.requires_grad_(False)
    info["compute"] = compute
    info["device"] = "cpu" if kind.startswith("int8") else str(device)
    # parameter count: from the FP32 architecture (quantised graphs pack weights, so count from the architecture definition)
    info["params"] = _count(build_arch(spec["arch_id"], pretrained=False)) if kind.startswith("int8") else _count(model)
    return model, info


# ------------------------------------------------------------------------------------------------ native-crash guard
_PROBE_CACHE = {}
_PROBE_CODE = (
    "import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, sys.argv[1]);"
    "import numpy as np, torch;"
    "from src.model_loader import load_model; from src.inference import predict;"
    "d = torch.device('cpu'); m, i = load_model(sys.argv[2], d);"
    "predict(m, i, (np.random.rand(64, 64, 3) * 255).astype('uint8'), d); print('PROBE_OK')"
)


def probe_runnable(key, timeout=180):
    """Run one tiny inference of `key` in a CHILD process. Some quantised kernels abort the interpreter
    (illegal instruction) on certain CPU / torch builds; a child process keeps the app alive. -> (ok, message)."""
    import subprocess, sys
    from config.model_config import DEMO_ROOT
    if key in _PROBE_CACHE:
        return _PROBE_CACHE[key]
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE_CODE, str(DEMO_ROOT), key], capture_output=True, text=True, timeout=timeout)
        ok = r.returncode == 0 and "PROBE_OK" in r.stdout
        msg = "ok" if ok else f"crashed or failed in a probe process (exit code {r.returncode}); " + (r.stderr.strip().splitlines() or [""])[-1][:200]
    except Exception as e:
        ok, msg = False, f"probe failed: {type(e).__name__}"
    _PROBE_CACHE[key] = (ok, msg)
    return ok, msg


def runnable(key):
    """Available on disk AND safe to execute here. Only the default-INT8 graph needs the subprocess probe."""
    if not available(key):
        return False
    if REGISTRY[key]["kind"] == "int8_full":
        return probe_runnable(key)[0]
    return True
