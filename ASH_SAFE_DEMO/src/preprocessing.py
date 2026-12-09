"""Preprocessing identical to the research pipeline.

* letterbox(): copied from preproc_v2/common.py (longer side -> 512, PIL BILINEAR, centred zero padding).
* normalize(): ImageNet mean/std on x/255 (notebook 05 `prep_np`, preproc_config_v2.json 'normalization').
* unletterbox(): APP-ONLY helper (not in the notebooks) that maps a 512x512 mask back to the original image size so the
  overlay can be drawn on the full-resolution upload. Official metrics are always computed in the 512x512 letterboxed space.
"""
import numpy as np
from PIL import Image
from config.model_config import IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD

BILINEAR = Image.Resampling.BILINEAR
NEAREST = Image.Resampling.NEAREST
_MEAN = np.array(IMAGENET_MEAN, np.float32)
_STD = np.array(IMAGENET_STD, np.float32)


def letterbox(arr, target_size=IMG_SIZE, is_mask=False, pad_value=0):
    h, w = arr.shape[:2]
    scale = target_size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    with Image.fromarray(arr) as im:
        r = np.asarray(im.resize((nw, nh), resample=NEAREST if is_mask else BILINEAR))
    canvas = np.full((target_size, target_size) + r.shape[2:], pad_value, dtype=r.dtype)
    top, left = (target_size - nh) // 2, (target_size - nw) // 2
    canvas[top:top + nh, left:left + nw, ...] = r
    return canvas, dict(scale=scale, top=top, left=left, new_width=nw, new_height=nh)


def load_rgb(file_or_path):
    """Open any PIL-readable image as RGB uint8 (handles palette/alpha/grayscale). Raises ValueError on invalid input."""
    try:
        with Image.open(file_or_path) as im:
            im.load()
            return np.asarray(im.convert("RGB"))
    except Exception as e:
        raise ValueError(f"Cannot read image: {type(e).__name__}: {e}") from e


def normalize(rgb512):
    x = (rgb512.astype(np.float32) / 255.0 - _MEAN) / _STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def preprocess(rgb):
    """rgb HxWx3 uint8 (original size) -> (tensor-ready float32 [1,3,512,512], letterboxed uint8 512x512x3, info)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image")
    lb, info = letterbox(rgb, IMG_SIZE, False)
    return normalize(lb), lb, info


def unletterbox(mask512, info, orig_hw):
    """Crop the letterbox padding and resize a binary mask back to (H, W) with nearest neighbour."""
    t, l, nh, nw = info["top"], info["left"], info["new_height"], info["new_width"]
    crop = mask512[t:t + nh, l:l + nw].astype(np.uint8) * 255
    h, w = orig_hw
    return np.asarray(Image.fromarray(crop).resize((w, h), NEAREST)) > 127
