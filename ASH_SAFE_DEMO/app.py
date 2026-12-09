"""ASH-SAFE: Lightweight Volcanic Plume Segmentation & Model Evaluation - interactive research demo.
Run:  streamlit run app.py
All predictions come from the real trained checkpoints; all quoted metrics are read from the research result files."""
import json
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import pandas as pd
import streamlit as st
import torch

from config.model_config import REGISTRY, ARMS, DEFAULT_MODEL, RESULTS
from src import evaluation as ev
from src.datasets import research_samples, load_research_sample, vigia_local_images, VIGIA_DIR
from src.inference import predict, benchmark
from src.model_loader import available, runnable, probe_runnable, load_model, CheckpointError
from src.preprocessing import load_rgb, letterbox
from src.utils import get_device, hardware_info
from src.visualization import overlay, mask_image, error_map, downscale, bar_chart

st.set_page_config(page_title="ASH-SAFE", page_icon="🌋", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1500px}
h1,h2,h3{letter-spacing:-0.01em}
.tag{display:inline-block;padding:2px 10px;border-radius:12px;font-size:0.78rem;font-weight:600;margin:2px 6px 6px 0}
.t-off{background:#E3F2F7;color:#115B73}.t-val{background:#EEE8FA;color:#4B2E8C}.t-live{background:#FFF0DC;color:#8A4B00}.t-ext{background:#FDE8E8;color:#9B1C1C}
.hero{border-bottom:2px solid #1F6F8B;padding-bottom:.4rem;margin-bottom:1rem}
.hero small{color:#5A6676;font-size:1.05rem}
</style>""", unsafe_allow_html=True)

DEVICE = get_device()
TAGS = {"official": '<span class="tag t-off">OFFICIAL TEST-SET RESULT</span>', "val": '<span class="tag t-val">VALIDATION RESULT</span>',
        "live": '<span class="tag t-live">LIVE MEASUREMENT (this machine)</span>', "ext": '<span class="tag t-ext">EXTERNAL / QUALITATIVE ONLY</span>'}


def tag(k):
    st.markdown(TAGS[k], unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading checkpoint...")
def cached_model(key, dev_str):
    return load_model(key, torch.device(dev_str))


@st.cache_data(show_spinner=False)
def cached_samples(split):
    return research_samples(split)


def get_model(key):
    """-> (model, info) or (None, None) after showing a readable error."""
    try:
        return cached_model(key, str(DEVICE))
    except FileNotFoundError as e:
        st.error(f"Checkpoint file not found for **{key}**: {e}")
    except CheckpointError as e:
        st.error(f"Checkpoint **{key}** could not be loaded: {e}")
    except Exception as e:
        st.error(f"Unexpected error loading {key}: {type(e).__name__}: {e}")
    return None, None


def model_options(roles=("teacher", "student"), only_precisions=None):
    return [k for k, s in REGISTRY.items() if s["role"] in roles and available(k) and (runnable(k) if k.endswith('int8_full') else True) and (only_precisions is None or k.split("|")[1] in only_precisions)]


def fmt_model(k):
    s = REGISTRY[k]
    return f"{s['label']}  -  {s['precision']}"


def pm(x):
    """'0.7613 ± 0.0631' -> (0.7613, 0.0631)"""
    a, b = str(x).split("±")
    return float(a), float(b)


# ------------------------------------------------------------------------------------------------------ input panel
def input_panel(key):
    """Image source selector shared by pages. Returns dict(rgb, gt, kind, name, empty, note) or None."""
    labels = {"research": "GuidedSAM-Plume sample (Mode 1)", "upload": "Upload image", "vigia": "VIGIA-PlumeData external (Mode 2)"}
    src = st.radio("Image source", list(labels), format_func=labels.get, key=f"{key}_src")
    if src == "research":
        split = st.selectbox("Split", ["test", "val", "train"], key=f"{key}_split",
                             help="Test frames were never used for training or model selection. Train/val frames were seen by the models.")
        df = cached_samples(split)
        if df.empty:
            st.warning("GuidedSAM-Plume preprocessing output not found (`preprocessing_output/`). Use Upload instead.")
            return None
        if split != "test":
            st.info(f"'{split}' frames were used for training / model selection: predictions on them are NOT a fair test.")
        vol = st.selectbox("Volcano", sorted(df.volcano.unique()), key=f"{key}_vol")
        sub = df[df.volcano == vol]
        seq = st.selectbox("Sequence", sorted(sub.sequence.unique()), key=f"{key}_seq")
        sub = sub[sub.sequence == seq].reset_index(drop=True)
        i = st.slider("Frame", 0, len(sub) - 1, 0, key=f"{key}_frame") if len(sub) > 1 else 0
        row = sub.iloc[i]
        rgb, gt, empty, note = load_research_sample(row)
        return dict(rgb=rgb, gt=gt, kind="research", name=f"{row.sample_id} ({split})", empty=empty, note=note)
    if src == "upload":
        up = st.file_uploader("JPG / JPEG / PNG", type=["jpg", "jpeg", "png"], key=f"{key}_up")
        if up is None:
            st.info("Upload a ground-based volcano image to run segmentation.")
            return None
        try:
            return dict(rgb=load_rgb(up), gt=None, kind="upload", name=up.name, empty=None, note="uploaded file")
        except ValueError as e:
            st.error(f"Invalid image: {e}")
            return None
    tag("ext")
    st.caption("VIGIA-PlumeData is an EXTERNAL dataset (multi-class labels, not binary plume masks). Predictions here are qualitative; no ground truth is used and no performance is claimed.")
    up = st.file_uploader("Upload a VIGIA image (or put files in sample_images/vigia_external/)", type=["jpg", "jpeg", "png"], key=f"{key}_vigia_up")
    if up is not None:
        try:
            return dict(rgb=load_rgb(up), gt=None, kind="vigia", name=f"VIGIA: {up.name}", empty=None, note="uploaded VIGIA file")
        except ValueError as e:
            st.error(f"Invalid image: {e}")
            return None
    local = vigia_local_images()
    if local:
        default_i = next((n for n, q in enumerate(local) if q.name == "image_65.jpg"), 0)   # presentation default
        p = st.selectbox("Local VIGIA images", local, index=default_i, format_func=lambda q: q.name, key=f"{key}_vigia_local")
        try:
            return dict(rgb=load_rgb(p), gt=None, kind="vigia", name=f"VIGIA: {p.name}", empty=None, note=f"local file {p.name}")
        except ValueError as e:
            st.error(f"Invalid image: {e}")
    else:
        st.info(f"No local VIGIA images found. Download from the VIGIA Drive folder and drop JPG/PNG files into `{VIGIA_DIR}` (see README), or upload above.")
    return None


# ------------------------------------------------------------------------------------------------------ pages
def model_card(key):
    s = REGISTRY[key]
    enc = "ResNet50" if s["arch_id"] == "unet_resnet50" else "MobileNetV3-Large"
    lines = [f"**{s['label']}**", f"- Architecture: U-Net + {enc}", f"- Precision: {s['precision']}", f"- Training signal: `{s['training_signal']}`", f"- Checkpoint: `{s['exp_id']}`"]
    try:
        _, info = cached_model(key, str(DEVICE))
        lines += [f"- Parameters: **{info['params'] / 1e6:.2f} M**", f"- File size: **{info['file_size_mb']:.1f} MB**", f"- Compute: {info['compute']}"]
    except Exception:
        pass
    st.markdown("\n".join(lines))
    if s["note"]:
        st.caption(s["note"])


def page_segmentation():
    st.subheader("Volcanic plume segmentation")
    left, right = st.columns([1, 2.6], gap="large")
    with left:
        item = input_panel("seg")
        opts = model_options()
        key = st.selectbox("Model", opts, index=opts.index(DEFAULT_MODEL) if DEFAULT_MODEL in opts else 0, format_func=fmt_model, key="seg_model")
        opacity = st.slider("Overlay opacity", 0.0, 1.0, 0.5, 0.05)
        model_card(key)
    with right:
        if item is None:
            st.info("Pick an image and a model on the left.")
            return
        model, info = get_model(key)
        if model is None:
            return
        rgb = item["rgb"]
        with st.spinner("Running inference..."):
            out = predict(model, info, rgb, DEVICE, warmup=not st.session_state.get(f"warm_{key}", False))
            st.session_state[f"warm_{key}"] = True
        h, w = rgb.shape[:2]
        c1, c2, c3 = st.columns(3)
        c1.image(downscale(rgb), caption=f"Original  ({w} x {h} px)", width='stretch')
        c2.image(downscale(mask_image(out["mask_orig"])), caption="Predicted binary mask", width='stretch')
        c3.image(downscale(overlay(rgb, out["mask_orig"], opacity)), caption="Segmentation overlay", width='stretch')
        tag("live")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Image size", f"{w} x {h}")
        m2.metric("Predicted plume pixels", f"{out['fg_pct_orig']:.2f} %")
        m3.metric("Inference (model only)", f"{out['model_ms']:.0f} ms")
        m4.metric("End-to-end", f"{out['e2e_ms']:.0f} ms", help="Preprocessing + model + mask generation")
        st.caption(f"{info['compute']} on {info['device'].upper()}. The first run of a model includes a warm-up pass that is excluded from timing. "
                   "The mask is predicted at 512x512 (letterboxed) and mapped back to the original size for display.")
        if item["kind"] == "research":
            gt = item["gt"]
            st.markdown("##### Ground truth (manual mask, 512x512 letterboxed space)")
            g1, g2, g3 = st.columns(3)
            g1.image(mask_image(gt), caption="Ground-truth mask" + (" (EMPTY: no plume)" if item["empty"] else ""), width='stretch')
            g2.image(error_map(out["mask512"], gt), caption="Green = TP, red = FP, blue = FN", width='stretch')
            s = ev.live_frame_scores(out["mask512"], gt)
            with g3:
                tag("live")
                if item["empty"]:
                    st.metric("False-positive pixels (empty frame)", f"{int(s['pred_fg_px'])}")
                else:
                    a, b = st.columns(2)
                    a.metric("Dice (this frame)", f"{s['dice']:.3f}")
                    b.metric("IoU (this frame)", f"{s['iou']:.3f}")
                    a.metric("Boundary F1 (frame)", f"{s['bf1']:.3f}")
                    b.metric("Recall (this frame)", f"{s['recall']:.3f}")
                st.caption("Single-frame illustration. Official results: Dashboard page.")
        elif item["kind"] == "vigia":
            st.warning("External qualitative demonstration only. VIGIA is not part of the GuidedSAM-Plume test set; no accuracy or generalisation claim is made.")


def page_compare():
    st.subheader("Teacher vs Student")
    left, right = st.columns([1, 2.6], gap="large")
    with left:
        item = input_panel("cmp")
        t_opts = model_options(("teacher",), ("fp32", "int8_decoder"))
        s_opts = model_options(("student",))
        tk = st.selectbox("Teacher", t_opts, format_func=fmt_model)
        sk = st.selectbox("Student", s_opts, index=s_opts.index(DEFAULT_MODEL) if DEFAULT_MODEL in s_opts else 0, format_func=fmt_model)
        opacity = st.slider("Overlay opacity", 0.0, 1.0, 0.5, 0.05, key="cmp_op")
    with right:
        if item is None:
            st.info("Pick an image on the left.")
            return
        mt, it = get_model(tk)
        ms, is_ = get_model(sk)
        if mt is None or ms is None:
            return
        rgb = item["rgb"]
        with st.spinner("Running both models..."):
            for k, m, i in ((tk, mt, it), (sk, ms, is_)):
                if not st.session_state.get(f"warm_{k}"):
                    predict(m, i, rgb, DEVICE)
                    st.session_state[f"warm_{k}"] = True
            ot, os_ = predict(mt, it, rgb, DEVICE), predict(ms, is_, rgb, DEVICE)
        c0, c1, c2 = st.columns(3)
        c0.image(downscale(rgb), caption="Original", width='stretch')
        c1.image(downscale(overlay(rgb, ot["mask_orig"], opacity)), caption=f"Teacher: {REGISTRY[tk]['label']}", width='stretch')
        c2.image(downscale(overlay(rgb, os_["mask_orig"], opacity, color=(46, 134, 171))), caption=f"Student: {REGISTRY[sk]['label']}", width='stretch')
        d1, d2 = st.columns(2)
        d1.image(downscale(mask_image(ot["mask_orig"])), caption="Teacher mask", width='stretch')
        d2.image(downscale(mask_image(os_["mask_orig"])), caption="Student mask", width='stretch')
        a, b = ot["mask512"], os_["mask512"]
        union = (a | b).sum()
        tag("live")
        tbl = pd.DataFrame({
            "": ["Parameters", "File size", "Precision / compute", "Inference, model only (ms)", "End-to-end (ms)", "Predicted plume pixels (%)"],
            "Teacher": [f"{it['params'] / 1e6:.2f} M", f"{it['file_size_mb']:.1f} MB", it["compute"], f"{ot['model_ms']:.0f}", f"{ot['e2e_ms']:.0f}", f"{ot['fg_pct_orig']:.2f}"],
            "Student": [f"{is_['params'] / 1e6:.2f} M", f"{is_['file_size_mb']:.1f} MB", is_["compute"], f"{os_['model_ms']:.0f}", f"{os_['e2e_ms']:.0f}", f"{os_['fg_pct_orig']:.2f}"]})
        st.dataframe(tbl, hide_index=True, width='stretch')
        st.caption(f"Teacher-Student mask agreement on this image (IoU between the two predicted masks): {(a & b).sum() / union:.3f}" if union else "Both models predict an empty mask.")
        if item["kind"] == "research":
            gt = item["gt"]
            ss, tt = ev.live_frame_scores(os_["mask512"], gt), ev.live_frame_scores(ot["mask512"], gt)
            if item["empty"]:
                st.caption(f"Empty-GT frame: false-positive pixels - Teacher {int(tt['pred_fg_px'])}, Student {int(ss['pred_fg_px'])}.")
            else:
                st.caption(f"This frame vs ground truth - Dice: Teacher {tt['dice']:.3f}, Student {ss['dice']:.3f}; BF1: Teacher {tt['bf1']:.3f}, Student {ss['bf1']:.3f}. "
                           "One frame says little: neither model wins on every image. See the Dashboard for test-set means.")
        else:
            st.caption("No ground truth for this image: the comparison is visual only.")


def page_dashboard():
    st.subheader("Model performance dashboard")
    t_test, t_val, t_eff, t_vol = st.tabs(["Official test set", "Validation (model selection)", "Efficiency & benchmarks", "Per volcano"])
    tbl = ev.official_test_table()
    with t_test:
        tag("official")
        if tbl is None:
            st.error("results/final_evaluation/metrics/final_comparison_table.csv not found.")
            return
        st.caption("118 test frames (112 non-empty, 6 empty), mean ± SD over 3 seeds, read verbatim from `results/final_evaluation/`. Metrics use non-empty frames only; "
                   "the empty-frame false-positive rate is separate (only 6 frames).")
        rows = []
        for _, r in tbl.iterrows():
            for m in ("dice", "iou", "bf1", "precision", "recall"):
                mu, sd = pm(r[m])
                rows.append(dict(model=r["model"], metric={"bf1": "BF1"}.get(m, m.capitalize() if m != "iou" else "IoU"), mean=mu, sd=sd))
        long = pd.DataFrame(rows)
        met = st.multiselect("Metrics", ["Dice", "IoU", "BF1", "Precision", "Recall"], default=["Dice", "IoU", "BF1"])
        fig = bar_chart(long[long.metric.isin(met)], "metric", "mean", color_col="model", err="sd", title="Test metrics (mean ± SD over 3 seeds)", height=430, text_fmt=".2f")
        fig.update_yaxes(range=[0.5, 0.97])
        fig.update_layout(barmode="group")
        st.plotly_chart(fig, width='stretch')
        st.dataframe(tbl[["model", "dice", "iou", "bf1", "precision", "recall", "empty-frame FP rate"]], hide_index=True, width='stretch')
        pr = ev.official_paired()
        if pr is not None:
            st.markdown("**Paired differences (group bootstrap, 7 session groups)**")
            st.dataframe(pr, hide_index=True, width='stretch')
        st.info("Reading guide: Teacher − Student Dice is +0.018 with a 95% interval that includes 0. Standard KD (K1) and Boundary-Aware KD (K2) did not improve on the "
                "baseline Student (E2). The ground-truth-boundary arm (K3, selected on validation) beat K2 on BF1. K3b has the best Student test Dice but was not selected on validation.")
        mac = ev.official_macro()
        if mac is not None:
            with st.expander("Pooled vs macro-averaged Dice / BF1 (Stromboli dominates the pooled test score)"):
                st.dataframe(mac, hide_index=True, width='stretch')
    with t_val:
        tag("val")
        v = ev.official_validation()
        if v is None:
            st.warning("results/training_analysis/aggregate_by_experiment.csv not found.")
        else:
            st.caption("Validation split, 3 seeds. These numbers drove model selection. Absolute values are NOT comparable with test numbers (test is an easier split).")
            vv = v[["label", "n_seeds", "dice_mean", "dice_std", "iou_mean", "bf1_mean", "bf1_std", "precision_mean", "recall_mean", "params", "gflops"]].copy()
            fig = bar_chart(vv, "label", "dice_mean", err="dice_std", title="Validation Dice (mean ± SD)", height=400, text_fmt=".3f")
            fig.update_yaxes(range=[0.6, 0.76])
            st.plotly_chart(fig, width='stretch')
            st.dataframe(vv.round(4), hide_index=True, width='stretch')
    with t_eff:
        bench, arch, dev = ev.official_benchmarks()
        tag("official")
        st.caption("Efficiency figures recorded by notebook 05 on the research laptop (RTX 4060 Laptop GPU + laptop CPU). This is not an edge device.")
        if arch is not None:
            a = arch.copy()
            a["model"] = a["arch"].map({"unet_mnv3": "Student (MobileNetV3-L)", "unet_resnet50": "Teacher (ResNet50)"})
            c1, c2, c3 = st.columns(3)
            c1.plotly_chart(bar_chart(a, "model", "params", title="Parameters", text_fmt=".3s", height=300), width='stretch')
            c2.plotly_chart(bar_chart(a, "model", "gflops", title="GFLOPs @512x512", text_fmt=".1f", height=300), width='stretch')
            c3.plotly_chart(bar_chart(a, "model", "size_mb", title="FP32 size (MB)", text_fmt=".1f", height=300), width='stretch')
            b = a.melt(id_vars="model", value_vars=["gpu_median_ms", "cpu_median_ms"], var_name="device", value_name="ms")
            b["device"] = b["device"].map({"gpu_median_ms": "GPU (RTX 4060 Laptop)", "cpu_median_ms": "CPU"})
            st.plotly_chart(bar_chart(b, "device", "ms", color_col="model", title="Median model-only latency, FP32, batch 1 (notebook 05 run)", ytitle="ms", height=340, text_fmt=".1f"), width='stretch')
        if bench is not None:
            st.markdown("**Backend benchmarks (K3 model, notebook 05)**")
            st.dataframe(bench[["backend", "device", "precision", "scope", "median_ms", "p95_ms", "fps"]].round(1), hide_index=True, width='stretch')
        if dev is not None:
            with st.expander("Benchmark hardware"):
                st.dataframe(dev, hide_index=True)
    with t_vol:
        tag("official")
        pv = ev.official_per_volcano()
        if pv is not None:
            fig = bar_chart(pv, "volcano", "dice", color_col="model", title="Test Dice per volcano (pooled over 3 seeds)", height=430, text_fmt=".2f")
            fig.update_layout(barmode="group")
            fig.update_yaxes(range=[0.5, 1.0])
            st.plotly_chart(fig, width='stretch')
            st.caption("Stromboli = 69 of 118 test frames; Eyjafjallajökull is one unseen sequence. Small groups, wide uncertainty.")
            st.dataframe(pv.round(3), hide_index=True, width='stretch')


def official_compression_rows(arm):
    spec = {"K3": "K3_E2", "E2": "E2", "K1": "K1_E2", "K2": "K2_E2", "K3b": "K3b_E2"}[arm]
    base = RESULTS / ("compression" if arm == "K3" else f"compression_extra/{spec}/compression") / "compression_results.json"
    hy = ev.official_int8_decoder()
    rows = []
    try:
        c = json.loads(base.read_text(encoding="utf8"))
        f32 = c["fp16"]["metrics_fp32"]
        rows.append(dict(format="FP32 (GPU)", test_dice=round(f32["dice"], 4), test_bf1=round(f32["bf1"], 4), size_MB=round(c["fp32"]["size_mb"], 1)))
        rows.append(dict(format="FP16", test_dice=round(c["fp16"]["metrics"]["dice"], 4), test_bf1=round(c["fp16"]["metrics"]["bf1"], 4), size_MB=round(c["fp16"]["size_mb"], 1)))
        rows.append(dict(format="INT8 default (collapsed)", test_dice=round(c["int8"]["metrics"]["dice"], 4), test_bf1=round(c["int8"]["metrics"]["bf1"], 4), size_MB=round(c["int8"]["size_mb"], 1)))
    except Exception as e:
        st.caption(f"Official FP16/INT8 result file not readable ({type(e).__name__}).")
    if hy and spec in hy and hy[spec].get("status") == "ok":
        h = hy[spec]
        rows.append(dict(format="INT8 decoder-only", test_dice=round(h["test_int8h"]["dice"], 4), test_bf1=round(h["test_int8h"]["bf1"], 4), size_MB=round(h["size_mb_int8_hybrid"], 1)))
    return pd.DataFrame(rows) if rows else None


def page_compression():
    st.subheader("Compression: FP32 / FP16 / INT8")
    st.markdown("Same input, same student arm, four stored formats. **Latency is measured live on this machine**; accuracy numbers come from the official notebook-05 result files.")
    left, right = st.columns([1, 2.6], gap="large")
    with left:
        item = input_panel("cmpr")
        arm = st.selectbox("Student arm", ["K3b", "K3", "E2", "K1", "K2"], format_func=lambda a: ARMS[a][0])
        iters = st.slider("Timing iterations", 3, 20, 8)
        go_btn = st.button("Run compression demo", type="primary")
        st.caption("INT8 variants run on CPU only (fbgemm). FP16 runs natively only on CUDA; on a CPU-only machine the FP16-stored weights are computed in FP32.")
    with right:
        st.caption("Hardware: " + " | ".join(f"{k}: {v}" for k, v in hardware_info().items()))
        if item is None or not go_btn:
            st.info("Choose an image and press **Run compression demo**.")
            return
        variants = [(f"{arm}|{p}", n) for p, n in (("fp32", "FP32"), ("fp16", "FP16"), ("int8_full", "INT8 default"), ("int8_decoder", "INT8 decoder-only")) if available(f"{arm}|{p}")]
        skipped = []
        for k, n in list(variants):
            if k.endswith("int8_full") and not runnable(k):
                variants.remove((k, n))
                skipped.append(f"{n}: not executed live - {probe_runnable(k)[1]}. Official (notebook-05) results are shown below.")
        res, masks = [], {}
        prog = st.progress(0.0)
        for j, (k, n) in enumerate(variants):
            m, i = get_model(k)
            if m is None:
                continue
            dv = torch.device(i["device"])
            o = predict(m, i, item["rgb"], dv)
            bm = benchmark(m, i, item["rgb"], dv, 2, iters)
            masks[n] = o["mask512"]
            res.append(dict(variant=n, file_MB=round(i["file_size_mb"], 1), params_M=round(i["params"] / 1e6, 2), compute=i["compute"], device=i["device"].upper(),
                            plume_pct=round(o["fg_pct_512"], 2), median_ms=round(bm["median_ms"], 1), p95_ms=round(bm["p95_ms"], 1)))
            prog.progress((j + 1) / len(variants))
        prog.empty()
        if not res:
            return
        base = masks.get("FP32")
        for r in res:
            if base is not None:
                a, b = masks[r["variant"]], base
                u = (a | b).sum()
                r["IoU vs FP32 mask"] = round(float((a & b).sum() / u), 3) if u else 1.0
        df = pd.DataFrame(res)
        for msg in skipped:
            st.warning(msg)
        tag("live")
        st.dataframe(df, hide_index=True, width='stretch')
        lb = letterbox(item["rgb"])[0]
        for c, (n, mk) in zip(st.columns(len(masks)), masks.items()):
            c.image(overlay(lb, mk, 0.5), caption=n, width='stretch')
        st.caption("'IoU vs FP32 mask' is agreement with the FP32 prediction on this one image, not accuracy. Latency is single-machine, batch 1; lower precision is not automatically faster.")
        st.plotly_chart(bar_chart(df, "variant", "median_ms", title="Live median latency (ms)", height=300, text_fmt=".0f"), width='stretch')
        tag("official")
        st.markdown("**Official test-set Dice / BF1 of the same checkpoints** (118 frames, single best-validation-seed checkpoint, from notebook-05 result files)")
        offs = official_compression_rows(arm)
        if offs is not None:
            st.dataframe(offs, hide_index=True, width='stretch')
        st.info("Findings from the notebooks: FP16 is effectively lossless (|ΔDice| ≤ 0.0005) at half the file size. Default INT8 converted without error but collapsed "
                "(test Dice 0.07–0.33), which only the accuracy check reveals. Keeping the encoder in FP32 (decoder-only INT8) restores quality (loss ≤ 0.011 Dice) at 2.5× smaller files. "
                "No edge-device deployment was tested.")


def page_about():
    st.subheader("About the research")
    st.caption("Source of truth: the project README, notebooks 04–06 and `results/final_evaluation/`. Nothing here is new analysis.")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("""
**Motivation.** Ground-based cameras can watch a volcano continuously. A pixel-level mask of the ash plume is the first step towards plume height, rise velocity and direction.
Plume boundaries are diffuse, partly transparent and easy to confuse with cloud, and large networks are costly.

**Research questions**
1. How much quality does the Student lose against the Teacher, and how much computation does it save?
2. Do knowledge distillation and boundary supervision improve the Student, and does the boundary source (Teacher vs ground truth) matter?
3. What do FP16 and INT8 quantisation cost in quality, size and speed?

**Architectures.** Both are U-Nets with ImageNet-pretrained encoders and the same decoder (2×2 transposed conv, skip concat, two 3×3 conv-BN-ReLU).

| | Teacher | Student |
|---|---|---|
| Encoder | ResNet50 | MobileNetV3-Large |
| Parameters | 68.22 M | 14.32 M |
| GFLOPs @512 | 93.18 | 22.10 |
| FP32 size | 260.5 MB | 54.7 MB |

**Data.** GuidedSAM-Plume v1 (LIRIS): 47 sequences, 759 frames, four volcanoes. Session-group split: 525 / 116 / 118 train / val / test frames. Letterbox to 512×512, ImageNet normalisation.
""")
    with b:
        st.markdown("""
**Training signals**

| ID | Signal |
|---|---|
| E2 | `L_seg` (BCE + soft Dice) |
| K1 | `L_seg + 0.5 L_KD` (standard KD, T=4) |
| K2 | `L_seg + 0.5 L_KD + 0.25 L_b,T + 0.25 L_b,G` (Boundary-Aware KD) |
| K3 | `L_seg + 0.25 L_b,G` (GT boundary only), **validation-selected** |
| K3b | `L_seg + 0.5 L_KD + 0.25 L_b,G` (exploratory) |

Boundary operator: morphological gradient `B(x) = clip(maxpool3(x) + maxpool3(−x), 0, 1)`.

**Compression.** FP16 weights; INT8 via PyTorch FX static PTQ (fbgemm, 32 calibration frames); decoder-only INT8; ONNX export (K3) for ONNX Runtime.

**Main findings (as reported)**
- The Student keeps ~97.6% of the Teacher's test Dice with 4.8× fewer parameters; the Dice difference's interval includes 0.
- Standard KD and Boundary-Aware KD did **not** improve on the baseline Student. GT-boundary supervision beat Teacher-boundary on BF1 (K2 − K3 = −0.031).
- FP16 is lossless; default INT8 failed; decoder-only INT8 costs ≤ 0.011 Dice.

**Limitations.** 3 seeds, 7 test session groups, Stromboli-dominated test split, untuned loss weights, split partly relies on file times, JPEG-compressed manual masks, laptop-only benchmarks. **No physical edge device and no TensorRT.**
""")
    st.markdown("---")
    st.markdown("**VIGIA-PlumeData (external, qualitative).** 256 images from 60+ volcanoes with 8-class labels (labelme); images were selected as free for non-commercial use from mixed sources. "
                "Its label scheme differs from our binary plume masks, so it is used only to visualise predictions; no metric is computed. Reference: Giffard-Roisin et al., Volcanica 2026 (preprint).")


# ------------------------------------------------------------------------------------------------------ shell
st.markdown('<div class="hero"><h1 style="margin:0">ASH-SAFE</h1><small><i>Lightweight Volcanic Plume Segmentation &amp; Model Evaluation</i></small></div>', unsafe_allow_html=True)
PAGES = {"Segmentation": page_segmentation, "Teacher vs Student": page_compare, "Performance Dashboard": page_dashboard,
         "Compression": page_compression, "About the Research": page_about}
with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.markdown("---")
    st.caption(f"Device: **{DEVICE.type.upper()}**" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    st.caption(f"Available checkpoints: {sum(available(k) for k in REGISTRY)}/{len(REGISTRY)}")
    st.caption("Demonstration app. Research results are read from the project's result files; live numbers are measured here.")
PAGES[page]()
