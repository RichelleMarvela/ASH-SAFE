"""Step 4 (v2): visual validation sheets. For every selected frame: raw image | preprocessed image | raw GT mask | preprocessed GT mask | overlay | zoom.

Usage: python -I preproc_v2/04_visual_validation.py [--root preprocessing_output_v2_staging]
Output: results_preprocess_v2/visual_validation/*.png and selection.csv
"""
import sys, argparse
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *

CELL = 256


def fit(arr_img, size=CELL, bg=(40, 40, 40)):
    im = arr_img.copy(); im.thumbnail((size, size)); c = Image.new("RGB", (size, size), bg); c.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2)); return c


def overlay(img, mask):
    a = np.asarray(img).astype(np.float32); m = mask > 0
    edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    a[m] = a[m] * 0.55 + np.array([255, 0, 0]) * 0.45; a[edge] = [255, 255, 0]
    return Image.fromarray(a.astype(np.uint8))


def zoom(img, mask, size=CELL):
    ys, xs = np.nonzero(mask > 0)
    if len(ys) == 0:
        cy, cx, half = 256, 256, 64
    else:
        cy, cx = int(ys.mean()), int(xs.mean()); half = max(24, int(1.5 * max(ys.max() - ys.min(), xs.max() - xs.min()) / 2) + 8)
    box = (max(0, cx - half), max(0, cy - half), min(512, cx + half), min(512, cy + half))
    return fit(img.crop(box), size)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=None); a = ap.parse_args()
    cfg = load_config(); S = cfg["image"]["target_size"]; thr = cfg["mask"]["mask_threshold"]
    root = Path(a.root) if a.root else PROJECT_ROOT / cfg["paths"]["output_root"]; raw = PROJECT_ROOT / cfg["paths"]["raw_root"]
    out = PROJECT_ROOT / cfg["paths"]["results_dir"] / "visual_validation"; out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.png"):
        f.unlink()
    m = pd.read_csv(root / cfg["paths"]["metadata_subdir"] / "preprocessing_manifest_v2.csv", dtype={"frame_id": str}); m["res"] = m.original_width.astype(str) + "x" + m.original_height.astype(str)
    m["ratio"] = m.processed_manual_foreground_pixels / (S * S); picks = []

    def take(df, why, n=1, largest=True):
        df = df.sort_values("ratio", ascending=not largest).head(n)
        for r in df.itertuples():
            picks.append((r.Index, why))
    ne = m[~m.is_empty]
    for (sp, vol), g in m.groupby(["split", "volcano"]):
        gne = g[~g.is_empty]
        if len(gne):
            take(gne, f"{sp}/{vol}: largest mask"); take(gne.iloc[(gne.ratio - gne.ratio.median()).abs().argsort()[:1]], f"{sp}/{vol}: median mask", largest=True)
    for res, g in ne.groupby("res"):
        take(g, f"source {res}: largest mask"); take(g, f"source {res}: smallest non-empty mask", largest=False)
    for sp, g in ne.groupby("split"):
        take(g, f"{sp}: smallest non-empty mask", n=2, largest=False)
    for sp, g in m[m.is_empty & ~m.downsampling_induced_empty].groupby("split"):
        take(g, f"{sp}: empty mask (raw empty)")
    take(m[m.downsampling_induced_empty], "DOWNSAMPLING-INDUCED empty (55 raw px -> 0)", n=3)
    sel = pd.DataFrame(picks, columns=["row", "why"]).drop_duplicates("row")
    rows = []
    for i, (ri, why) in enumerate(zip(sel.row, sel.why)):
        r = m.loc[ri]
        with Image.open(raw / r.source_image_path) as im:
            rimg = im.convert("RGB")
        with Image.open(raw / r.source_manual_mask_path) as im:
            rmask_gray = np.asarray(im.convert("L"))
        rmask = (rmask_gray > thr).astype(np.uint8) * 255
        pimg = Image.open(root / r.output_image_path).convert("RGB"); pmask = np.asarray(Image.open(root / r.output_manual_mask_path).convert("L"))
        rmask_img = Image.fromarray(rmask).convert("RGB")
        panels = [fit(rimg), fit(pimg), fit(rmask_img), fit(Image.fromarray(pmask).convert("RGB")), fit(overlay(pimg, pmask)), zoom(overlay(pimg, pmask), pmask)]
        # alignment check: mask mapped back onto the raw grid must agree with the raw mask (IoU)
        t, l, h, w = int(r.padding_top), int(r.padding_left), int(r.new_height), int(r.new_width)
        back = np.asarray(Image.fromarray(pmask[t:t + h, l:l + w]).resize((rmask.shape[1], rmask.shape[0]), NEAREST)) > 0
        inter, uni = int((back & (rmask > 0)).sum()), int((back | (rmask > 0)).sum()); iou = inter / uni if uni else 1.0
        rows.append(dict(sheet=i // 6 + 1, split=r.split, volcano=r.volcano, sequence=r.sequence, frame_id=r.frame_id, source_resolution=r.res, why=why, raw_fg_px=int(r.original_manual_foreground_pixels),
                         processed_fg_px=int(r.processed_manual_foreground_pixels), backprojection_iou=round(iou, 4)))
        sheet_i = i // 6
        if i % 6 == 0:
            canvas = Image.new("RGB", (6 * CELL + 7 * 4, 6 * (CELL + 34) + 24), (20, 20, 20)); d = ImageDraw.Draw(canvas)
            d.text((6, 4), "raw image | preprocessed 512 | raw GT (>127) | preprocessed GT | overlay (yellow = contour) | zoom", fill=(255, 255, 255))
        y = 22 + (i % 6) * (CELL + 34)
        for k, p in enumerate(panels):
            canvas.paste(p, (4 + k * (CELL + 4), y))
        d.text((6, y + CELL + 2), f"[{r.split}] {r.sequence[-48:]} /{r.frame_id}  src {r.res}  scale {r.resize_scale:.3f}  raw fg {int(r.original_manual_foreground_pixels)} px -> {int(r.processed_manual_foreground_pixels)} px   | {why}", fill=(255, 255, 0))
        d.text((6, y + CELL + 16), f"mask back-projected onto raw grid: IoU vs raw GT = {iou:.3f}", fill=(180, 255, 180))
        if i % 6 == 5 or i == len(sel) - 1:
            canvas.save(out / f"sheet_{sheet_i + 1:02d}.png")
    meta = pd.DataFrame(rows); meta.to_csv(out / "selection.csv", index=False)
    print(f"[visual] {len(meta)} frames, {meta.sheet.max()} sheets -> {out}")
    print(f"[visual] back-projection IoU (non-empty): min {meta[meta.raw_fg_px > 0].backprojection_iou.min():.3f}  median {meta[meta.raw_fg_px > 0].backprojection_iou.median():.3f}")
    print(meta.groupby("split").size().to_dict(), "| volcanoes:", sorted(meta.volcano.unique()), "| resolutions:", sorted(meta.source_resolution.unique()))


if __name__ == "__main__":
    main()
