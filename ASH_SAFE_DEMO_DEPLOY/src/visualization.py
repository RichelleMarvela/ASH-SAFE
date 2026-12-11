import numpy as np
import plotly.graph_objects as go
from PIL import Image

ACCENT = (255, 99, 71)
COLORS = {"teacher": "#E4572E", "student": "#2E86AB", "accent": "#17A398", "grey": "#8D99AE"}


def _edge(mask):
    m = mask.astype(bool)
    p = np.pad(m, 1)
    inner = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return m & ~inner


def overlay(rgb, mask, opacity=0.5, color=ACCENT, outline=True):
    """Blend a binary mask (same HxW as rgb) onto the image; optional 1px contour for readability."""
    out = rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    col = np.array(color, np.float32)
    out[m] = (1 - opacity) * out[m] + opacity * col
    if outline:
        out[_edge(m)] = col
    return out.clip(0, 255).astype(np.uint8)


def mask_image(mask, fg=(255, 255, 255), bg=(18, 22, 30)):
    out = np.empty(mask.shape + (3,), np.uint8)
    out[:] = bg
    out[mask.astype(bool)] = fg
    return out


def error_map(pred, gt):
    """TP green, FP red, FN blue, TN dark (diagnostic for samples that have ground truth)."""
    out = np.zeros(pred.shape + (3,), np.uint8) + np.array((18, 22, 30), np.uint8)
    p, g = pred.astype(bool), gt.astype(bool)
    out[p & g] = (60, 200, 120)
    out[p & ~g] = (230, 70, 70)
    out[~p & g] = (70, 120, 240)
    return out


def downscale(img, max_side=900):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return np.asarray(Image.fromarray(img).resize((round(w * s), round(h * s)), Image.Resampling.BILINEAR))


def bar_chart(df, x, y, color_col=None, title="", ytitle="", err=None, height=340, text_fmt=".3f", colors=None):
    fig = go.Figure()
    if color_col:
        for k, g in df.groupby(color_col, sort=False):
            fig.add_bar(x=g[x], y=g[y], name=str(k), error_y=dict(type="data", array=g[err]) if err else None,
                        marker_color=(colors or {}).get(k), text=g[y], texttemplate="%{text:" + text_fmt + "}", textposition="outside")
    else:
        fig.add_bar(x=df[x], y=df[y], error_y=dict(type="data", array=df[err]) if err else None, text=df[y],
                    texttemplate="%{text:" + text_fmt + "}", textposition="outside", marker_color=COLORS["student"])
    fig.update_layout(title=title, yaxis_title=ytitle, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      template="plotly_white", legend=dict(orientation="h", y=-0.2), uniformtext_minsize=8)
    return fig
