"""Shared helpers for ASH-SAFE preprocessing v2. Every v2 script reads preproc_config_v2.json through load_config()."""
import json, hashlib, re
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "preproc_config_v2.json"
if hasattr(Image, "Resampling"):
    BILINEAR, NEAREST = Image.Resampling.BILINEAR, Image.Resampling.NEAREST
else:  # pragma: no cover
    BILINEAR, NEAREST = Image.BILINEAR, Image.NEAREST


def load_config(path=None):
    with open(path or CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg, path=None):
    with open(path or CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_triplets(cfg):
    """Independent discovery of (image, gt_manual, gt_GuidedSAM) triplets from the RAW dataset by file stem."""
    raw = PROJECT_ROOT / cfg["paths"]["raw_root"]
    d = cfg["paths"]["raw_dirs"]
    rows = []
    for seq_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        imgs = {p.stem: p for p in (seq_dir / d["image"]).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
        man = {p.stem: p for p in (seq_dir / d["manual_mask"]).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
        gs = {p.stem: p for p in (seq_dir / d["guidedsam_mask"]).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
        for stem in sorted(set(imgs) & set(man) & set(gs)):
            rows.append(dict(sequence=seq_dir.name, frame_id=stem,
                             source_image_path=str(imgs[stem].relative_to(raw)), source_manual_mask_path=str(man[stem].relative_to(raw)),
                             source_guidedsam_mask_path=str(gs[stem].relative_to(raw))))
    return pd.DataFrame(rows)


def volcano_of(seq):
    return seq.split("_")[0]


def camera_of(seq):
    if seq.startswith("Stromboli"):
        return "Stromboli|" + ("A2C3" if "A2C3" in seq else "Sniffer+UV" if "Sniffer+UV" in seq else "Sniffer only")
    if seq.startswith("Sakurajima"):
        return "Sakurajima|" + ("2023" if "_2023_" in seq else "2019_Paper" if "Paper" in seq else "2019_Analysis")
    return volcano_of(seq)


def clip_base_of(seq):
    """Name-sibling key: 'STR-20250923_3a' and '..._3b' -> same base; 'Carolina_I' and 'Carolina_I_bis' -> same base."""
    s = re.sub(r"_bis$", "", seq)
    return re.sub(r"(?<=\d)[a-z]$", "", s)


def letterbox(arr, target_size, is_mask, pad_value=0):
    """Identical algorithm to the v1 pipeline (verified pixel-identical): longer side -> target_size, PIL bilinear/nearest,
    centered padding. Returns (canvas, info)."""
    h, w = arr.shape[:2]
    scale = target_size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    with Image.fromarray(arr) as im:
        r = np.asarray(im.resize((nw, nh), resample=NEAREST if is_mask else BILINEAR))
    canvas = np.full((target_size, target_size) + r.shape[2:], pad_value, dtype=r.dtype)
    top, left = (target_size - nh) // 2, (target_size - nw) // 2
    canvas[top:top + nh, left:left + nw, ...] = r
    return canvas, dict(scale=scale, top=top, left=left, new_width=nw, new_height=nh)


def binarize_mask(arr, thr):
    return ((arr > thr).astype(np.uint8)) * 255
