"""Live demo: does restoring a blurred photo help object detection?   Run with:  uv run python -m deblurdet app"""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd
import streamlit as st

from deblurdet import config
config.set_root(os.environ.get("DEBLURDET_ROOT", os.getcwd()))
from deblurdet import demo_core as dc  # noqa: E402

st.set_page_config(page_title="DeblurDet demo", page_icon="🔍", layout="wide")
st.markdown("<style>.block-container{padding-top:1.4rem;} h4{margin-top:0.8rem;}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Starting the engine ...")
def get_engine():
    return dc.Engine()


@st.cache_data(show_spinner=False)
def get_test_items():
    return dc.test_items()


eng = get_engine()
variants = dc.list_variants()
vmap = {v.key: v for v in variants}
detectors = dc.list_detectors()
dmap = {d.key: d for d in detectors}

# ============================================================================ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    st.caption(eng.gpu_info())
    default_v = ["original", "deblurdet", "nafnet16_l1"] + [k for k in ("gopro_w64", "gopro_w32", "reds_w64") if k in vmap][:1]
    sel_v = st.multiselect("Restoration variants (columns)", [v.key for v in variants], default=[k for k in default_v if k in vmap],
                           format_func=lambda k: vmap[k].label)
    default_d = ["base"] + [d.key for d in detectors if d.key == "ft_blurred"]
    sel_d = st.multiselect("Detectors (rows)", [d.key for d in detectors], default=[k for k in default_d if k in dmap],
                           format_func=lambda k: dmap[k].label)
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05, help="Only detections with at least this confidence are drawn and counted.")
    max_side = st.select_slider("Max image side (px)", [640, 960, 1280, 1600], value=1280)
    tile = st.selectbox("Restoration tile size", [256, 512, 768, 0], index=1, format_func=lambda t: "whole image" if t == 0 else f"{t} px")
    show_labels = st.checkbox("Show class + confidence on boxes", True)
    highlight = st.checkbox("Highlight objects only the fine-tuned detector finds", True,
                            help="Magenta thick boxes = found by this detector but not by the off-the-shelf detector on the same image.")
    show_heat = st.checkbox("Show change heat-maps", True)
    st.divider()
    st.caption("Missing a model? Pretrained NAFNet weights go in ./weights (see README). Trained models come from ./runs.")
eng.tile = tile


# ============================================================================ main analysis / rendering
def render(img, prefix, gt=None, sharp=None):
    vlist = [vmap[k] for k in sel_v]
    dlist = [dmap[k] for k in sel_d]
    if not vlist or not dlist:
        st.warning("Choose at least one restoration variant and one detector in the sidebar.")
        return

    # --- blur meter
    score = dc.sharpness_score(img)
    ref = eng.blur_reference()
    text, blurry = dc.blur_verdict(score, ref)
    c1, c2 = st.columns([1, 3])
    c1.metric("Sharpness score", f"{score:.2f}", help="log10 of the Laplacian variance (640 px); lower = blurrier")
    if blurry is None:
        c2.info(f"Blur meter: {text}.")
    elif blurry:
        c2.warning(f"**Looks blurry** – {text}. The fine-tuned detector is the better choice for this kind of image.")
    else:
        c2.success(f"**Looks fairly sharp** – {text}. The off-the-shelf detector should be fine; the fine-tuned one is a blur specialist.")

    # --- restoration
    restored, errs = {}, {}
    with st.spinner("Restoring the image with the selected models ..."):
        for v in vlist:
            try:
                restored[v.key] = eng.restore(img, v)
            except Exception as e:  # keep the demo alive
                errs[v.key] = f"{type(e).__name__}: {e}"
    for k, e in errs.items():
        st.error(f"{vmap[k].label}: {e}")
    ok_v = [v for v in vlist if v.key in restored]
    if not ok_v:
        return

    # --- detection (always at a low confidence floor; the slider only filters)
    dets, derr = {}, {}
    need = list(dlist) + ([dmap["base"]] if highlight and "base" not in sel_d else [])
    with st.spinner("Running detectors ..."):
        for d in need:
            for v in ok_v:
                try:
                    dets[(d.key, v.key)] = eng.detect(restored[v.key][0], d)
                except Exception as e:
                    derr[d.key] = f"{type(e).__name__}: {e}"
    for k, e in derr.items():
        st.error(f"{dmap[k].label}: {e}")
    dlist = [d for d in dlist if d.key not in derr]
    if not dlist:
        return

    rows, panels, all_dets = [], {}, []
    for d in dlist:
        names = eng.names(d)
        st.markdown(f"#### {d.label}")
        cols = st.columns(len(ok_v))
        for col, v in zip(cols, ok_v):
            im, ms = restored[v.key]
            f = dc.filter_dets(dets[(d.key, v.key)], conf)
            hl = None
            if highlight and d.key != "base" and ("base", v.key) in dets:
                hl = dc.only_in(f, dc.filter_dets(dets[("base", v.key)], conf))
            col.caption(f"**{v.label}**" + (f" · {ms:.0f} ms" if v.kind != "original" else ""))
            drawn = dc.draw(im, f, names, hl, show_labels)
            col.image(drawn, width="stretch")
            m1, m2, m3 = col.columns(3)
            m1.metric("Objects", len(f))
            m2.metric("Mean conf.", f"{f[:, 4].mean():.2f}" if len(f) else "–")
            row = dict(variant=v.label, detector=d.label, objects=len(f), mean_conf=float(f[:, 4].mean()) if len(f) else 0.0, ms=ms)
            if gt is not None:
                sc = dc.score_reference(f, gt)
                m3.metric("Found", f"{sc['found']}/{sc['total']}", help="Reference objects (from the sharp frame) matched by this panel (IoU >= 0.5, same class)")
                row.update(found=sc["found"], total=sc["total"], extra=sc["extra"])
            elif hl is not None:
                m3.metric("New", int(hl.sum()), help="Detections not found by the off-the-shelf detector on the same image")
                row["new"] = int(hl.sum())
            else:
                m3.metric("Max conf.", f"{f[:, 4].max():.2f}" if len(f) else "–")
            with col.expander("Detections (class, confidence)"):
                st.dataframe(dc.det_table(f, names, hl), hide_index=True, width="stretch")
            rows.append(row)
            panels[f"{d.key}__{v.key}.png"] = drawn
            for x in f:
                all_dets.append(dict(detector=d.label, variant=v.label, cls=names.get(int(x[5]), int(x[5])), confidence=round(float(x[4]), 4),
                                     x1=round(float(x[0]), 4), y1=round(float(x[1]), 4), x2=round(float(x[2]), 4), y2=round(float(x[3]), 4)))

    # --- summary
    st.markdown("#### Summary")
    df = pd.DataFrame(rows)
    a, b = st.columns(2)
    a.caption("Objects detected (at the chosen confidence)")
    a.bar_chart(df.pivot(index="variant", columns="detector", values="objects"))
    b.caption("Mean detection confidence")
    b.bar_chart(df.pivot(index="variant", columns="detector", values="mean_conf"))
    if "found" in df:
        st.caption("Reference objects found (from the sharp frame)")
        st.dataframe(df[["detector", "variant", "found", "total", "extra"]].rename(columns={"extra": "extra boxes"}), hide_index=True, width="stretch")

    # --- how much did each model change the image?
    if show_heat:
        others = [v for v in ok_v if v.kind != "original"]
        if others:
            st.markdown("#### How much did each restoration change the image?")
            st.caption("|restored − original| amplified ×10 (brighter = larger change). Black = identical.")
            cols = st.columns(len(others))
            stat_rows = []
            for col, v in zip(cols, others):
                im, ms = restored[v.key]
                mad, p = dc.change_stats(img, im)
                col.image(dc.heatmap(img, im), width="stretch")
                note = " – almost no change" if mad < 1.0 else ""
                col.caption(f"**{v.label}**  \nmean |Δ| = {mad:.2f}/255 · PSNR vs original = {p:.1f} dB{note}")
                stat_rows.append(dict(variant=v.label, mean_abs_change=round(mad, 2), psnr_vs_original=round(p, 2), ms=round(ms)))

    # --- quality against the sharp frame (test browser / playground)
    if sharp is not None:
        st.markdown("#### Image quality against the sharp frame")
        q = []
        for v in ok_v:
            p, s = dc.quality_vs(sharp, restored[v.key][0])
            q.append({"variant": v.label, "PSNR (dB)": round(p, 2), "SSIM": round(s, 3)})
        st.dataframe(pd.DataFrame(q), hide_index=True, width="stretch")

    # --- downloads
    if st.checkbox("Prepare downloads (annotated panels + detections CSV)", key=f"dl_{prefix}"):
        files = dict(panels)
        files["detections.csv"] = pd.DataFrame(all_dets).to_csv(index=False)
        files["summary.csv"] = df.to_csv(index=False)
        st.download_button("⬇️ Download results (.zip)", dc.make_zip(files), file_name=f"deblurdet_{prefix}.zip", mime="application/zip", key=f"dlb_{prefix}")


# ============================================================================ modes
st.title("🔍 DeblurDet – does restoring a blurred photo help object detection?")
st.caption("Compare restoration models (ours and pretrained) and detectors on the same image, with class and confidence for every box.")
mode = st.radio("Mode", ["📷 Your image", "🗂️ Test-set browser", "🌀 Blur playground", "📦 Batch", "ℹ️ About & results"], horizontal=True, label_visibility="collapsed")

if mode == "📷 Your image":
    src = st.radio("Image source", ["Upload a photo", "Take a photo with the camera"], horizontal=True)
    data = None
    if src.startswith("Upload"):
        up = st.file_uploader("Drop a (preferably motion-blurred) photo", type=["jpg", "jpeg", "png", "webp", "bmp"])
        data = up.getvalue() if up else None
    else:
        cam = st.camera_input("Take a picture")
        data = cam.getvalue() if cam else None
    if data is None:
        st.info("Upload or capture an image to start. Try a handheld shot of a street with moving people or vehicles. "
                "No photo at hand? Use the **Test-set browser** or the **Blur playground**.")
    else:
        try:
            img = dc.resize_max(dc.decode_image(data), max_side)
            render(img, "own")
        except Exception as e:
            st.error(f"Could not process the image: {e}")

elif mode == "🗂️ Test-set browser":
    try:
        items = get_test_items()
    except (Exception, SystemExit):  # SystemExit from missing data
        st.error("The test set is not available. Run `prepare` and `pseudo-labels --split test` first (data/ must exist in this folder).")
        st.stop()
    a, b = st.columns([1, 2])
    ter = a.radio("Blur severity", ["all", "heavy", "medium", "light"], horizontal=True)
    pool = [it for it in items if ter == "all" or it["tercile"] == ter]
    if "tb_idx" not in st.session_state:
        st.session_state.tb_idx = 1
    st.session_state.tb_idx = int(min(max(1, st.session_state.tb_idx), len(pool)))
    if a.button("🎲 Random image"):
        st.session_state.tb_idx = random.randint(1, len(pool))
    idx = b.slider(f"Image number (1–{len(pool)})", 1, len(pool), key="tb_idx")
    it = pool[idx - 1]
    blur, sharp, gt = dc.load_test_item(it)
    blur_s, sharp_s = dc.resize_max(blur, max_side), dc.resize_max(sharp, max_side)
    names = eng.names(dmap["base"])
    c1, c2 = st.columns([1, 2])
    c1.image(dc.draw_reference(sharp_s, gt, names), width="stretch",
             caption=f"Sharp frame with the {len(gt)} reference objects (YOLOv8m) · blur: {it['tercile']} · PSNR(blurred, sharp) = {it['blur_psnr']:.1f} dB")
    c2.info("The reference boxes come from a stronger detector run on the **sharp** frame. Each panel below shows how many of them "
            "that detector can still find when it only sees the **blurred** image (or a restored version of it).")
    render(blur_s, f"test{it['id']}", gt=gt, sharp=sharp_s)

elif mode == "🌀 Blur playground":
    st.caption("Create motion blur on a sharp photo and see how each model reacts. Note: this is *synthetic linear* blur, unlike the "
               "one-second averaged blur in SloMoBlur, so the models may behave differently.")
    src = st.radio("Sharp image", ["Upload a sharp photo", "Use a sharp test frame"], horizontal=True)
    sharp0 = None
    if src.startswith("Upload"):
        up = st.file_uploader("Sharp photo", type=["jpg", "jpeg", "png", "webp", "bmp"], key="pg_up")
        if up:
            sharp0 = dc.decode_image(up.getvalue())
    else:
        try:
            items = get_test_items()
            n = st.number_input("Test frame number", 1, len(items), 1)
            sharp0 = dc.load_test_item(items[int(n) - 1])[1]
        except (Exception, SystemExit):
            st.error("The test set is not available in this folder.")
    if sharp0 is not None:
        sharp0 = dc.resize_max(sharp0, max_side)
        a, b = st.columns(2)
        length = a.slider("Blur length (px)", 3, 101, 31, 2)
        angle = b.slider("Blur angle (degrees)", 0, 180, 0, 5)
        blurred = dc.motion_blur(sharp0, length, angle)
        c1, c2 = st.columns(2)
        c1.image(sharp0, caption="Sharp original", width="stretch")
        c2.image(blurred, caption=f"Synthetic motion blur (length {length}, angle {angle}°)", width="stretch")
        render(blurred, "play", sharp=sharp0)
    else:
        st.info("Choose a sharp image to start.")

elif mode == "📦 Batch":
    files = st.file_uploader("Upload several photos", type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True)
    if files and st.button(f"Run on {len(files)} image(s)"):
        vlist = [vmap[k] for k in sel_v]
        dlist = [dmap[k] for k in sel_d]
        rows, prog = [], st.progress(0.0)
        for i, f in enumerate(files[:30]):
            try:
                img = dc.resize_max(dc.decode_image(f.getvalue()), max_side)
            except Exception:
                continue
            for v in vlist:
                try:
                    im, ms = eng.restore(img, v)
                except Exception as e:
                    st.error(f"{f.name} / {v.label}: {e}")
                    continue
                for d in dlist:
                    fd = dc.filter_dets(eng.detect(im, d), conf)
                    rows.append(dict(image=f.name, variant=v.label, detector=d.label, objects=len(fd),
                                     mean_conf=round(float(fd[:, 4].mean()), 3) if len(fd) else 0.0, ms=round(ms)))
            prog.progress((i + 1) / min(len(files), 30))
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True, width="stretch")
            st.bar_chart(df.groupby(["variant", "detector"])["objects"].mean().unstack())
            st.download_button("⬇️ Download table (.csv)", df.to_csv(index=False), file_name="batch_results.csv", mime="text/csv")
    elif not files:
        st.info("Upload up to 30 images; the table lists detections and mean confidence for every variant and detector.")

else:
    st.subheader("What this project found")
    st.markdown(
        "- **Motion blur is costly:** on the test set, YOLOv8s drops from **0.645 to 0.257 mAP@0.5** and recall from **0.92 to 0.35**.\n"
        "- **Our deblurring models do not help:** DeblurDet / NAFNet-16 / U-Net stay within +0.06 dB of the blurred input – the *change heat-maps* show why.\n"
        "- **Adapting the detector does:** YOLOv8s fine-tuned on blurred images reaches **0.383 mAP@0.5 and 0.70 recall**; the same recipe on sharp images does not (0.182).\n"
        "- **Likely reason:** each blurred image averages about a second of video, while the sharp reference is a single frame – objects in it can be nearly invisible in the blurred image.\n"
        "- **Caveats:** only 4 test scenes, pseudo-labels instead of human labels, a specialist detector (worse on sharp images)."
    )
    sp = config.results_dir() / "test" / "summary.csv"
    if sp.exists():
        d = pd.read_csv(sp)
        d = d[d.subset == "all"][["label", "mAP50", "mAP50_95", "recall", "precision", "fp_per_img", "psnr"]]
        st.markdown("##### Test-set results (from your own evaluation run)")
        st.dataframe(d.round(3), hide_index=True, width="stretch")
        st.bar_chart(d.set_index("label")["mAP50"])
    figs = config.results_dir() / "figures"
    if figs.exists():
        with st.expander("Figures from the evaluation"):
            for p in sorted(figs.glob("*.png")):
                st.image(str(p), caption=p.name, width="stretch")
    st.subheader("Suggested talk track for the live demo")
    st.markdown(
        "1. *Test-set browser, a heavy-blur image:* the sharp frame has many objects; the blurred image hides most of them.\n"
        "2. *Off-the-shelf row:* DeblurDet and NAFNet panels look identical to the original – open the heat-maps: almost no change.\n"
        "3. *Pretrained NAFNet column:* it does change the image visibly – compare its detections (it may or may not help).\n"
        "4. *Fine-tuned detector row:* magenta boxes are objects only the fine-tuned detector finds; compare *Found k/N*.\n"
        "5. *Blur playground / your own photo:* try synthetic blur or an upload; use the sharpness score as a router between the two detectors."
    )
