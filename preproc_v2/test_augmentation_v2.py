"""Tests that PROVE the augmentation fixes (run with a Python that has torch, e.g. the gpuenv conda env).

Usage:  python preproc_v2/test_augmentation_v2.py [--root <preprocessing root>]
Writes results_preprocess_v2/augmentation_test_report.json and exits non-zero if any test FAILS.
"""
import sys, json, hashlib, argparse, random
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, PROJECT_ROOT
from dataset_v2 import (PreprocessedPlumeDatasetV2, build_loaders_v2, set_epoch_v2, sample_seed, sample_aug_params, apply_augmentation)

RESULTS = {}


def record(name, ok, detail):
    RESULTS[name] = dict(status="PASS" if ok else "FAIL", detail=detail)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=None); args = ap.parse_args()
    cfg = load_config(); aug = cfg["augmentation"]; root = args.root
    tr = PreprocessedPlumeDatasetV2("train", root=root, augment=True, return_params=True)
    base = int(aug["base_seed"])

    # 0. config actually used by the loader == config file
    record("config_used_by_loader", tr.aug == aug and tr.base_seed == base and list(tr.mean) == [np.float32(v) for v in cfg["normalization"]["mean"]]
           and list(tr.std) == [np.float32(v) for v in cfg["normalization"]["std"]], "loader.aug / base_seed / mean / std equal preproc_config_v2.json")

    # 1. sampled parameter ranges + frequencies
    P = [sample_aug_params(random.Random(sample_seed(base, e, i)), aug) for e in range(5) for i in range(2000)]
    ang = np.array([p["angle"] for p in P]); sc = np.array([p["scale"] for p in P]); br = np.array([p["brightness"] for p in P]); co = np.array([p["contrast"] for p in P])
    flip = np.mean([p["flip"] for p in P]); photo = np.mean([p["photo"] for p in P])
    ok = (ang.min() >= -aug["rotation_degrees_max"] and ang.max() <= aug["rotation_degrees_max"] and sc.min() >= aug["scale_range"][0] and sc.max() <= aug["scale_range"][1]
          and br.min() >= aug["brightness_range"][0] and br.max() <= aug["brightness_range"][1] and co.min() >= aug["contrast_range"][0] and co.max() <= aug["contrast_range"][1]
          and abs(flip - aug["horizontal_flip_prob"]) < 0.02 and abs(photo - aug["brightness_contrast_prob"]) < 0.02)
    record("param_ranges_and_probabilities", ok, f"10000 draws: angle[{ang.min():.2f},{ang.max():.2f}] scale[{sc.min():.3f},{sc.max():.3f}] bright[{br.min():.3f},{br.max():.3f}] "
           f"contrast[{co.min():.3f},{co.max():.3f}] flip={flip:.3f} photo={photo:.3f}")

    # 2. same image, different epochs -> different augmentation
    idxs = list(range(0, len(tr), max(1, len(tr) // 12)))[:12]; epochs = list(range(6)); distinct_p, distinct_img = [], []
    for i in idxs:
        outs = [tr[(i, e)] for e in epochs]
        distinct_p.append(len({json.dumps(o["aug_params"], sort_keys=True) for o in outs})); distinct_img.append(len({sha(o["image"].numpy()) for o in outs}))
    record("augmentation_differs_between_epochs", min(distinct_p) == len(epochs) and min(distinct_img) == len(epochs),
           f"{len(idxs)} samples x {len(epochs)} epochs: distinct param sets per sample min={min(distinct_p)}/{len(epochs)}, distinct image tensors min={min(distinct_img)}/{len(epochs)}")

    # 3. reproducibility with the same seed (fresh instances), and sensitivity to the seed
    a = PreprocessedPlumeDatasetV2("train", root=root, augment=True, return_params=True); b = PreprocessedPlumeDatasetV2("train", root=root, augment=True, return_params=True)
    same = all(sha(a[(i, 3)]["image"].numpy()) == sha(b[(i, 3)]["image"].numpy()) and sha(a[(i, 3)]["mask"].numpy()) == sha(b[(i, 3)]["mask"].numpy()) for i in idxs)
    b.base_seed = base + 1
    diff = sum(sha(a[(i, 3)]["image"].numpy()) != sha(b[(i, 3)]["image"].numpy()) for i in idxs)
    record("reproducible_with_same_seed", same and diff == len(idxs), f"same (seed,epoch,idx) -> identical image+mask for {len(idxs)} samples: {same}; different base seed changes {diff}/{len(idxs)} samples")

    # 4. val/test: no augmentation, deterministic, cannot be enabled
    for split in ("val", "test"):
        ds = PreprocessedPlumeDatasetV2(split, root=root, return_params=True); rows = ds.rows
        ok = not ds.augment
        for i in range(0, len(ds), max(1, len(ds) // 10)):
            o1, o2, o3 = ds[i], ds[(i, 0)], ds[(i, 7)]
            r = rows[i]
            raw = (np.asarray(Image.open(ds.root / r["output_image_path"]).convert("RGB")).astype(np.float32) / 255 - ds.mean) / ds.std
            ok &= (o1["aug_params"] is None) and torch.equal(o1["image"], o2["image"]) and torch.equal(o1["image"], o3["image"]) and np.allclose(o1["image"].numpy(), raw.transpose(2, 0, 1), atol=0)
        try:
            PreprocessedPlumeDatasetV2(split, root=root, augment=True); raised = False
        except ValueError:
            raised = True
        record(f"{split}_no_augmentation_deterministic", ok and raised, f"augment={ds.augment}; identical across epochs and equal to plain normalized PNG; augment=True raises ValueError: {raised}")
    te = PreprocessedPlumeDatasetV2("train", root=root, augment=False, return_params=True)
    record("train_eval_no_augmentation", all(te[(i, e)]["aug_params"] is None and torch.equal(te[(i, 0)]["image"], te[(i, e)]["image"]) for i in idxs for e in (0, 5)),
           "train split with augment=False is deterministic (used for training-set metrics)")

    # 5. geometry: image and mask receive identical transforms; mask stays binary; padding stays 0
    rng = random.Random(0); worst, binary_ok, pad_ok, n = 1.0, True, True, 300
    yy, xx = np.mgrid[0:512, 0:512]
    for k in range(n):
        cy, cx, ry, rx = rng.randint(180, 330), rng.randint(150, 360), rng.randint(20, 70), rng.randint(20, 90)
        m = (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1).astype(np.uint8); m[:112] = 0; m[400:] = 0
        valid = np.zeros((512, 512), np.uint8); valid[112:400] = 1
        img = np.repeat((m * 255)[..., None], 3, 2).astype(np.uint8)
        p = sample_aug_params(random.Random(k), aug); p["photo"] = False
        gi, gm, gv = apply_augmentation(img, m, valid, p)
        binary_ok &= set(np.unique(gm)) <= {0, 1}
        inter = ((gi[..., 0] > 127) & (gm > 0)).sum(); uni = ((gi[..., 0] > 127) | (gm > 0)).sum()
        worst = min(worst, inter / max(uni, 1))
        pad_ok &= int(gi[gv == 0].max()) == 0 and int(gm[gv == 0].max()) == 0
    record("image_mask_identical_geometry", worst > 0.95 and binary_ok and pad_ok, f"{n} synthetic samples: min IoU(image>127, mask)={worst:.3f}; mask values subset of {{0,1}}: {binary_ok}; padding stays 0: {pad_ok}")
    img = np.repeat(np.where(valid > 0, 100, 0)[..., None], 3, 2).astype(np.uint8); p = dict(angle=0.0, scale=1.0, flip=False, photo=True, brightness=1.15, contrast=0.85)
    gi, _, _ = apply_augmentation(img, np.zeros((512, 512), np.uint8), valid, p)
    record("photometric_keeps_padding_black", int(gi[valid == 0].max()) == 0 and int(gi[valid > 0].mean()) != 100, f"padding max={int(gi[valid == 0].max())}, valid-region mean {gi[valid > 0].mean():.1f} (was 100)")

    # 6. real DataLoader with persistent workers: epoch must reach the workers (epoch travels with the index)
    L = build_loaders_v2(batch_size=8, num_workers=2, persistent_workers=True, root=root); L["datasets"]["train"].return_params = True
    seen = {}
    for e in range(3):
        set_epoch_v2(L, e)
        for bi, batch in enumerate(L["train"]):
            for idx, prm in zip(batch["index"], batch["aug_params"]):
                seen.setdefault(idx, {})[e] = prm
            if bi == 0 and e == 0:
                first_epoch0 = [sha(batch["image"].numpy())]
    differ = all(len({json.dumps(v[e], sort_keys=True) for e in v}) == 3 for v in seen.values() if len(v) == 3)
    expected = all(seen[i][e] == sample_aug_params(random.Random(sample_seed(base, e, i)), aug) for i in list(seen)[:60] for e in seen[i])
    record("persistent_workers_receive_epoch", len(seen) == len(L["datasets"]["train"]) and differ and expected,
           f"persistent_workers=True, 2 workers, 3 epochs, {len(seen)} samples: every sample got 3 different parameter sets: {differ}; parameters equal the (seed,epoch,idx) recomputation: {expected}")
    # sampler order changes per epoch and is reproducible
    s1 = [list(i for i, _ in L["train_sampler"].__iter__())]; set_epoch_v2(L, 1); o1 = [i for i, _ in L["train_sampler"]]; set_epoch_v2(L, 2); o2 = [i for i, _ in L["train_sampler"]]; set_epoch_v2(L, 1); o1b = [i for i, _ in L["train_sampler"]]
    record("sampler_shuffle_epoch_dependent_reproducible", o1 != o2 and o1 == o1b, "shuffle order differs between epochs and is identical when the same epoch is replayed")
    # whole-pipeline reproducibility across two independent loaders
    def batch_hashes(loader_dict, epoch, nb=3):
        set_epoch_v2(loader_dict, epoch); out = []
        for bi, batch in enumerate(loader_dict["train"]):
            out.append((sha(batch["image"].numpy()), sha(batch["mask"].numpy())))
            if bi + 1 >= nb: break
        return out
    h1 = batch_hashes(L, 1); L2 = build_loaders_v2(batch_size=8, num_workers=0, root=root)
    h2 = batch_hashes(L2, 1)
    record("reproducible_loader_across_runs", h1 == h2, "two independent loaders (2 persistent workers vs 0 workers) give identical first batches for the same epoch")
    ev = {k: [(sha(b["image"].numpy())) for bi, b in zip(range(3), L[k])] for k in ("val", "test", "train_eval")}
    ev2 = {k: [(sha(b["image"].numpy())) for bi, b in zip(range(3), L2[k])] for k in ("val", "test", "train_eval")}
    record("eval_loaders_deterministic", ev == ev2 and not any(L["datasets"][k].augment for k in ("val", "test", "train_eval")) and L["datasets"]["train"].augment,
           "val/test/train_eval loaders identical across loaders; only the training dataset has augmentation enabled")
    batch = next(iter(L["val"]))
    record("guidedsam_not_loaded_by_default", "guidedsam_mask" not in batch and batch["image"].shape[1:] == (3, 512, 512) and batch["mask"].shape[1:] == (1, 512, 512),
           f"batch keys={sorted(batch.keys())}; image {tuple(batch['image'].shape)} mask {tuple(batch['mask'].shape)}")
    del L

    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / "augmentation_test_report.json"
    out.write_text(json.dumps(dict(root=str(root or cfg["paths"]["output_root"]), tests=RESULTS, n_fail=sum(v["status"] == "FAIL" for v in RESULTS.values())), indent=2), encoding="utf-8")
    print(f"\nreport -> {out}   FAIL count: {sum(v['status'] == 'FAIL' for v in RESULTS.values())}")
    sys.exit(1 if any(v["status"] == "FAIL" for v in RESULTS.values()) else 0)


if __name__ == "__main__":
    main()
