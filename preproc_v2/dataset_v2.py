"""ASH-SAFE dataset loader v2.

* reads preproc_config_v2.json (single source of truth) and <output_root>/metadata/<split>_metadata_v2.csv
* target = gt_manual; GuidedSAM is NOT loaded unless load_guidedsam=True (never used for loss / evaluation)
* ImageNet normalization applied at load time only (PNG files stay RGB uint8)
* augmentation: training split only, epoch-aware. The RNG seed is derived from (base_seed, epoch, sample_index), and the epoch travels
  WITH the sample index (EpochShuffleSampler yields (index, epoch) tuples), so it also works with persistent DataLoader workers.
* val / test: deterministic, augmentation can never be enabled.

Drop-in use in the master notebook (same batch keys as v1: image [B,3,H,W], mask [B,1,H,W], sequence, frame_id, is_empty):

    from preproc_v2.dataset_v2 import build_loaders_v2, set_epoch_v2
    L = build_loaders_v2(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
    train_loader, train_eval_loader, val_loader, test_loader = L["train"], L["train_eval"], L["val"], L["test"]
    for epoch in range(NUM_EPOCHS):
        set_epoch_v2(L, epoch)          # <- required once per epoch; makes augmentation differ between epochs
        ...
"""
import sys, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Sampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, PROJECT_ROOT, BILINEAR, NEAREST

FLIP_LR = Image.Transpose.FLIP_LEFT_RIGHT if hasattr(Image, "Transpose") else Image.FLIP_LEFT_RIGHT


def sample_seed(base_seed, epoch, idx):
    """seed = combine(base_seed, epoch, idx) -- matches augmentation.seed_strategy in preproc_config_v2.json."""
    return ((int(base_seed) * 1000003) + int(epoch)) * 1000003 + int(idx)


def sample_aug_params(rng, aug):
    """All parameters are drawn in a fixed order, so the same seed always gives the same parameters."""
    return dict(angle=rng.uniform(-aug["rotation_degrees_max"], aug["rotation_degrees_max"]),
                scale=rng.uniform(*aug["scale_range"]),
                flip=rng.random() < aug["horizontal_flip_prob"],
                photo=rng.random() < aug["brightness_contrast_prob"],
                brightness=rng.uniform(*aug["brightness_range"]),
                contrast=rng.uniform(*aug["contrast_range"]))


def _scale_crop_or_pad(pil_img, scale, resample):
    size = pil_img.size[0]
    new_size = max(1, round(size * scale))
    resized = pil_img.resize((new_size, new_size), resample=resample)
    canvas = Image.new(pil_img.mode, (size, size), 0)
    if new_size >= size:
        off = (new_size - size) // 2
        canvas.paste(resized.crop((off, off, off + size, off + size)), (0, 0))
    else:
        off = (size - new_size) // 2
        canvas.paste(resized, (off, off))
    return canvas


def apply_augmentation(image, mask, valid, p):
    """image HxWx3 uint8, mask HxW uint8 {0,1}, valid HxW uint8 {0,1} (1 = real image content, 0 = letterbox padding).
    Image, mask and valid map receive IDENTICAL geometric transforms; mask/valid use nearest-neighbour. The photometric change is
    applied to valid pixels only, so padding stays exactly 0 (v1 also modified the padding)."""
    ims = [(Image.fromarray(image), BILINEAR), (Image.fromarray(mask), NEAREST), (Image.fromarray(valid), NEAREST)]
    if p["flip"]:
        ims = [(im.transpose(FLIP_LR), r) for im, r in ims]
    if p["angle"] != 0.0:
        ims = [(im.rotate(p["angle"], resample=r, fillcolor=0), r) for im, r in ims]
    if p["scale"] != 1.0:
        ims = [(_scale_crop_or_pad(im, p["scale"], r), r) for im, r in ims]
    img = np.asarray(ims[0][0]).copy(); m = (np.asarray(ims[1][0]) > 0).astype(np.uint8); v = np.asarray(ims[2][0]) > 0
    if p["photo"] and v.any():
        f = img.astype(np.float32); mean = f[v].mean()
        f = np.clip(((f - mean) * p["contrast"] + mean) * p["brightness"], 0, 255).astype(np.uint8)
        img = np.where(v[..., None], f, img)
    return img, m, v.astype(np.uint8)


class EpochShuffleSampler(Sampler):
    """Yields (index, epoch) tuples. Call set_epoch(e) once per epoch (shuffle order and augmentation both depend on the epoch)."""

    def __init__(self, n, base_seed, shuffle=True):
        self.n, self.base_seed, self.shuffle, self.epoch = n, int(base_seed), shuffle, 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.n

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator().manual_seed(self.base_seed * 1000003 + self.epoch)
            order = torch.randperm(self.n, generator=g).tolist()
        else:
            order = list(range(self.n))
        return iter([(i, self.epoch) for i in order])


class PreprocessedPlumeDatasetV2(Dataset):
    def __init__(self, split, config_path=None, root=None, augment=None, load_guidedsam=False, return_params=False):
        self.cfg = load_config(config_path)
        self.split = split
        self.root = Path(root) if root else PROJECT_ROOT / self.cfg["paths"]["output_root"]
        self.meta = pd.read_csv(self.root / self.cfg["paths"]["metadata_subdir"] / f"{split}_metadata_v2.csv", dtype={"frame_id": str})
        self.rows = self.meta.to_dict("records")
        want = (split in self.cfg["augmentation"]["applied_to_splits"]) if augment is None else bool(augment)
        if want and split not in self.cfg["augmentation"]["applied_to_splits"]:
            raise ValueError(f"augmentation is not allowed on split '{split}' (config: {self.cfg['augmentation']['applied_to_splits']})")
        self.augment, self.aug = want, self.cfg["augmentation"]
        n = self.cfg["normalization"]
        self.mean = np.array(n["mean"], np.float32); self.std = np.array(n["std"], np.float32); self.scale = float(n["scale"])
        self.base_seed = int(self.aug["base_seed"]); self.epoch = 0
        self.load_guidedsam, self.return_params = load_guidedsam, return_params

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, item):
        idx, epoch = item if isinstance(item, tuple) else (int(item), self.epoch)
        r = self.rows[idx]
        with Image.open(self.root / r["output_image_path"]) as im:
            image = np.asarray(im.convert("RGB"))
        with Image.open(self.root / r["output_manual_mask_path"]) as im:
            mask = (np.asarray(im.convert("L")) > 0).astype(np.uint8)
        params = None
        if self.augment:
            valid = np.zeros(mask.shape, np.uint8)
            t, l, h, w = int(r["padding_top"]), int(r["padding_left"]), int(r["new_height"]), int(r["new_width"])
            valid[t:t + h, l:l + w] = 1
            params = sample_aug_params(random.Random(sample_seed(self.base_seed, epoch, idx)), self.aug)
            image, mask, _ = apply_augmentation(image, mask, valid, params)
        x = (image.astype(np.float32) / self.scale - self.mean) / self.std
        out = {"image": torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), "mask": torch.from_numpy(mask.astype(np.float32)),
               "sequence": str(r["sequence"]), "frame_id": str(r["frame_id"]), "session_group": str(r["session_group"]),
               "is_empty": bool(mask.sum() == 0), "index": idx}
        if self.load_guidedsam:
            with Image.open(self.root / r["output_guidedsam_mask_path"]) as im:
                out["guidedsam_mask"] = torch.from_numpy((np.asarray(im.convert("L")) > 0).astype(np.float32))
        if self.return_params:
            out["aug_params"] = params
        return out


def plume_collate_fn(batch):
    out = {"image": torch.stack([b["image"] for b in batch]), "mask": torch.stack([b["mask"] for b in batch]).unsqueeze(1),
           "sequence": [b["sequence"] for b in batch], "frame_id": [b["frame_id"] for b in batch],
           "session_group": [b["session_group"] for b in batch], "is_empty": [b["is_empty"] for b in batch],
           "index": [b["index"] for b in batch]}
    if "guidedsam_mask" in batch[0]:
        out["guidedsam_mask"] = torch.stack([b["guidedsam_mask"] for b in batch]).unsqueeze(1)
    if "aug_params" in batch[0]:
        out["aug_params"] = [b["aug_params"] for b in batch]
    return out


def build_loaders_v2(batch_size=2, num_workers=0, persistent_workers=False, config_path=None, root=None, load_guidedsam=False, pin_memory=False):
    cfg = load_config(config_path); seed = cfg["augmentation"]["base_seed"]
    ds = {"train": PreprocessedPlumeDatasetV2("train", config_path, root, augment=True, load_guidedsam=load_guidedsam),
          "train_eval": PreprocessedPlumeDatasetV2("train", config_path, root, augment=False, load_guidedsam=load_guidedsam),
          "val": PreprocessedPlumeDatasetV2("val", config_path, root, augment=False, load_guidedsam=load_guidedsam),
          "test": PreprocessedPlumeDatasetV2("test", config_path, root, augment=False, load_guidedsam=load_guidedsam)}
    kw = dict(batch_size=batch_size, num_workers=num_workers, collate_fn=plume_collate_fn, pin_memory=pin_memory,
              persistent_workers=bool(persistent_workers and num_workers > 0))
    sampler = EpochShuffleSampler(len(ds["train"]), seed, shuffle=True)
    return {"train": DataLoader(ds["train"], sampler=sampler, **kw), "train_eval": DataLoader(ds["train_eval"], shuffle=False, **kw),
            "val": DataLoader(ds["val"], shuffle=False, **kw), "test": DataLoader(ds["test"], shuffle=False, **kw),
            "train_sampler": sampler, "datasets": ds, "config": cfg}


def set_epoch_v2(loaders, epoch):
    """Must be called once per epoch before iterating the training loader."""
    loaders["train_sampler"].set_epoch(epoch); loaders["datasets"]["train"].set_epoch(epoch)
