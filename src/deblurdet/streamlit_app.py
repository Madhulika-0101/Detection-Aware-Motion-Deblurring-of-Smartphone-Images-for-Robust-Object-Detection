"""Live demo: does restoring a blurred photo help object detection?   Run with:  uv run python -m deblurdet app"""
from __future__ import annotations  # Enable postponed evaluation of type annotations

import os  # Import os to read DEBLURDET_ROOT environment variable
import random  # Import random for selecting random test-set images

import numpy as np  # Import NumPy (kept for numeric compatibility)
import pandas as pd  # Import pandas for tables and CSV exports
import streamlit as st  # Import Streamlit for interactive web UI

from deblurdet import config  # Import config module before setting project root
config.set_root(os.environ.get("DEBLURDET_ROOT", os.getcwd()))  # Configure project root before demo_core lookups
from deblurdet import demo_core as dc  # noqa: E402 - import demo backend after root is set

st.set_page_config(page_title="DeblurDet demo", page_icon="🔍", layout="wide")  # Configure wide Streamlit page layout
st.markdown("<style>.block-container{padding-top:1.4rem;} h4{margin-top:0.8rem;}</style>", unsafe_allow_html=True)  # Tighten top padding


@st.cache_resource(show_spinner="Starting the engine ...")  # Cache model Engine across Streamlit reruns
def get_engine():  # Create and return singleton demo_core Engine
    return dc.Engine()  # Instantiate Engine


@st.cache_data(show_spinner=False)  # Cache loaded test-set metadata across reruns
def get_test_items():  # Load test evaluation items tagged with blur terciles
    return dc.test_items()  # Fetch test items


eng = get_engine()  # Retrieve cached Engine instance
variants = dc.list_variants()  # Discover available restoration variants
vmap = {v.key: v for v in variants}  # Map variant key -> Variant object
detectors = dc.list_detectors()  # Discover available YOLO detectors
dmap = {d.key: d for d in detectors}  # Map detector key -> DetectorSpec object

# ============================================================================ sidebar
with st.sidebar:  # Render configuration controls in the left sidebar
    st.header("⚙️ Settings")  # Sidebar header
    st.caption(eng.gpu_info())  # Display GPU model and memory usage
    default_v = ["original", "deblurdet", "nafnet16_l1"] + [k for k in ("gopro_w64", "gopro_w32", "reds_w64") if k in vmap][:1]  # Default columns
    sel_v = st.multiselect("Restoration variants (columns)", [v.key for v in variants], default=[k for k in default_v if k in vmap],  # Variant selector
                           format_func=lambda k: vmap[k].label)  # Display friendly labels
    default_d = ["base"] + [d.key for d in detectors if d.key == "ft_blurred"]  # Default detector rows
    sel_d = st.multiselect("Detectors (rows)", [d.key for d in detectors], default=[k for k in default_d if k in dmap],  # Detector selector
                           format_func=lambda k: dmap[k].label)  # Display friendly labels
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05, help="Only detections with at least this confidence are drawn and counted.")  # Conf slider
    max_side = st.select_slider("Max image side (px)", [640, 960, 1280, 1600], value=1280)  # Max input resolution slider
    tile = st.selectbox("Restoration tile size", [256, 512, 768, 0], index=1, format_func=lambda t: "whole image" if t == 0 else f"{t} px")  # Tile selector
    show_labels = st.checkbox("Show class + confidence on boxes", True)  # Toggle text labels on bounding boxes
    highlight = st.checkbox("Highlight objects only the fine-tuned detector finds", True,  # Toggle magenta highlight for novel boxes
                            help="Magenta thick boxes = found by this detector but not by the off-the-shelf detector on the same image.")  # Highlight help
    show_heat = st.checkbox("Show change heat-maps", True)  # Toggle restoration change heatmaps
    st.divider()  # Draw sidebar horizontal divider
    st.caption("Missing a model? Pretrained NAFNet weights go in ./weights (see README). Trained models come from ./runs.")  # Weights tip
eng.tile = tile  # Update Engine tile size from sidebar selection


# ============================================================================ main analysis / rendering
def render(img, prefix, gt=None, sharp=None):  # Run blur meter, restoration, detection, and render full dashboard
    vlist = [vmap[k] for k in sel_v]  # Resolve selected Variant objects
    dlist = [dmap[k] for k in sel_d]  # Resolve selected DetectorSpec objects
    if not vlist or not dlist:  # Prompt user if either selection is empty
        st.warning("Choose at least one restoration variant and one detector in the sidebar.")  # Show warning banner
        return  # Abort rendering

    # --- blur meter
    score = dc.sharpness_score(img)  # Compute Laplacian sharpness score of input image
    ref = eng.blur_reference()  # Load cached blurred/sharp reference score distributions
    text, blurry = dc.blur_verdict(score, ref)  # Compare input score against reference distributions
    c1, c2 = st.columns([1, 3])  # Two-column layout for metric and advice banner
    c1.metric("Sharpness score", f"{score:.2f}", help="log10 of the Laplacian variance (640 px); lower = blurrier")  # Display metric
    if blurry is None:  # Show neutral info if reference test data is unavailable
        c2.info(f"Blur meter: {text}.")  # Info banner
    elif blurry:  # Recommend fine-tuned blur specialist when image appears blurry
        c2.warning(f"**Looks blurry** – {text}. The fine-tuned detector is the better choice for this kind of image.")  # Warning banner
    else:  # Recommend off-the-shelf detector when image appears fairly sharp
        c2.success(f"**Looks fairly sharp** – {text}. The off-the-shelf detector should be fine; the fine-tuned one is a blur specialist.")  # Success banner

    # --- restoration
    restored, errs = {}, {}  # Store restored images/timings and any per-variant error messages
    with st.spinner("Restoring the image with the selected models ..."):  # Show loading spinner during inference
        for v in vlist:  # Restore input with each selected variant
            try:  # Catch per-model errors without crashing the dashboard
                restored[v.key] = eng.restore(img, v)  # Run cached restoration
            except Exception as e:  # keep the demo alive
                errs[v.key] = f"{type(e).__name__}: {e}"  # Record error string for display
    for k, e in errs.items():  # Display error banners for failed variants
        st.error(f"{vmap[k].label}: {e}")  # Show error
    ok_v = [v for v in vlist if v.key in restored]  # Keep variants that succeeded
    if not ok_v:  # Stop if all selected restoration variants failed
        return  # Early exit

    # --- detection (always at a low confidence floor; the slider only filters)
    dets, derr = {}, {}  # Store cached detections and any detector errors
    need = list(dlist) + ([dmap["base"]] if highlight and "base" not in sel_d else [])  # Include 'base' if needed for highlight diff
    with st.spinner("Running detectors ..."):  # Show spinner during YOLO inference
        for d in need:  # Run each required detector across every restored variant
            for v in ok_v:  # Iterate over successful restoration variants
                try:  # Catch detector failures gracefully
                    dets[(d.key, v.key)] = eng.detect(restored[v.key][0], d)  # Run cached detection
                except Exception as e:  # Record detector error message
                    derr[d.key] = f"{type(e).__name__}: {e}"  # Store error string
    for k, e in derr.items():  # Render error banners for failed detectors
        st.error(f"{dmap[k].label}: {e}")  # Show error
    dlist = [d for d in dlist if d.key not in derr]  # Keep detectors that succeeded
    if not dlist:  # Stop if no detectors succeeded
        return  # Early exit

    rows, panels, all_dets = [], {}, []  # Collect summary rows, downloadable panel PNGs, and raw box records
    for d in dlist:  # Render one row of image panels per detector
        names = eng.names(d)  # Load class name mapping for detector d
        st.markdown(f"#### {d.label}")  # Display detector subheading
        cols = st.columns(len(ok_v))  # Create one column per restoration variant
        for col, v in zip(cols, ok_v):  # Populate panel for (detector d, variant v)
            im, ms = restored[v.key]  # Unpack restored image and latency in ms
            f = dc.filter_dets(dets[(d.key, v.key)], conf)  # Filter cached detections by slider confidence
            hl = None  # Default novel-box highlight mask to None
            if highlight and d.key != "base" and ("base", v.key) in dets:  # Highlight detections missed by off-the-shelf YOLOv8s
                hl = dc.only_in(f, dc.filter_dets(dets[("base", v.key)], conf))  # Compute novel-box boolean mask
            col.caption(f"**{v.label}**" + (f" · {ms:.0f} ms" if v.kind != "original" else ""))  # Panel caption with latency
            drawn = dc.draw(im, f, names, hl, show_labels)  # Render bounding boxes onto restored image
            col.image(drawn, width="stretch")  # Display annotated panel image
            m1, m2, m3 = col.columns(3)  # Three compact metric tiles below image
            m1.metric("Objects", len(f))  # Total detected boxes
            m2.metric("Mean conf.", f"{f[:, 4].mean():.2f}" if len(f) else "–")  # Mean box confidence
            row = dict(variant=v.label, detector=d.label, objects=len(f), mean_conf=float(f[:, 4].mean()) if len(f) else 0.0, ms=ms)  # Summary row
            if gt is not None:  # When reference GT boxes are available, score recall against sharp GT
                sc = dc.score_reference(f, gt)  # Match predictions to sharp-frame pseudo-GT
                m3.metric("Found", f"{sc['found']}/{sc['total']}", help="Reference objects (from the sharp frame) matched by this panel (IoU >= 0.5, same class)")  # Display found/total
                row.update(found=sc["found"], total=sc["total"], extra=sc["extra"])  # Add GT matching stats to summary row
            elif hl is not None:  # Otherwise show count of novel detections relative to base detector
                m3.metric("New", int(hl.sum()), help="Detections not found by the off-the-shelf detector on the same image")  # Display new box count
                row["new"] = int(hl.sum())  # Record new count
            else:  # Fall back to showing maximum detection confidence
                m3.metric("Max conf.", f"{f[:, 4].max():.2f}" if len(f) else "–")  # Display max confidence
            with col.expander("Detections (class, confidence)"):  # Collapsible per-box table
                st.dataframe(dc.det_table(f, names, hl), hide_index=True, width="stretch")  # Show sorted detections DataFrame
            rows.append(row)  # Append panel summary row
            panels[f"{d.key}__{v.key}.png"] = drawn  # Save annotated panel for ZIP download
            for x in f:  # Append each box to flattened CSV export list
                all_dets.append(dict(detector=d.label, variant=v.label, cls=names.get(int(x[5]), int(x[5])), confidence=round(float(x[4]), 4),  # Box metadata
                                     x1=round(float(x[0]), 4), y1=round(float(x[1]), 4), x2=round(float(x[2]), 4), y2=round(float(x[3]), 4)))  # Normalized coords

    # --- summary
    st.markdown("#### Summary")  # Summary charts section header
    df = pd.DataFrame(rows)  # Convert panel summary rows to DataFrame
    a, b = st.columns(2)  # Two side-by-side summary bar charts
    a.caption("Objects detected (at the chosen confidence)")  # Chart 1 caption
    a.bar_chart(df.pivot(index="variant", columns="detector", values="objects"))  # Bar chart of object counts
    b.caption("Mean detection confidence")  # Chart 2 caption
    b.bar_chart(df.pivot(index="variant", columns="detector", values="mean_conf"))  # Bar chart of mean confidence
    if "found" in df:  # Show reference-object matching table if sharp GT was provided
        st.caption("Reference objects found (from the sharp frame)")  # Table caption
        st.dataframe(df[["detector", "variant", "found", "total", "extra"]].rename(columns={"extra": "extra boxes"}), hide_index=True, width="stretch")  # Render table

    # --- how much did each model change the image?
    if show_heat:  # Render amplified pixel-difference heatmaps when enabled
        others = [v for v in ok_v if v.kind != "original"]  # Exclude un-modified 'original' variant
        if others:  # Only show section if at least one restoration variant ran
            st.markdown("#### How much did each restoration change the image?")  # Section heading
            st.caption("|restored − original| amplified ×10 (brighter = larger change). Black = identical.")  # Heatmap legend
            cols = st.columns(len(others))  # Create one column per restored variant
            stat_rows = []  # Collect change statistics
            for col, v in zip(cols, others):  # Render heatmap and MAD/PSNR caption per variant
                im, ms = restored[v.key]  # Unpack restored image and latency
                mad, p = dc.change_stats(img, im)  # Compute mean absolute pixel change and PSNR vs original
                col.image(dc.heatmap(img, im), width="stretch")  # Display Inferno change heatmap
                note = " – almost no change" if mad < 1.0 else ""  # Flag near-identity outputs
                col.caption(f"**{v.label}**  \nmean |Δ| = {mad:.2f}/255 · PSNR vs original = {p:.1f} dB{note}")  # Show stats caption
                stat_rows.append(dict(variant=v.label, mean_abs_change=round(mad, 2), psnr_vs_original=round(p, 2), ms=round(ms)))  # Record stats

    # --- quality against the sharp frame (test browser / playground)
    if sharp is not None:  # Display PSNR and SSIM against sharp ground truth when available
        st.markdown("#### Image quality against the sharp frame")  # Section heading
        q = []  # Collect quality rows
        for v in ok_v:  # Score each restored variant against sharp reference
            p, s = dc.quality_vs(sharp, restored[v.key][0])  # Compute PSNR and SSIM
            q.append({"variant": v.label, "PSNR (dB)": round(p, 2), "SSIM": round(s, 3)})  # Append rounded quality row
        st.dataframe(pd.DataFrame(q), hide_index=True, width="stretch")  # Render quality table

    # --- downloads
    if st.checkbox("Prepare downloads (annotated panels + detections CSV)", key=f"dl_{prefix}"):  # Lazily build ZIP download
        files = dict(panels)  # Copy panel PNG dictionary
        files["detections.csv"] = pd.DataFrame(all_dets).to_csv(index=False)  # Serialize all detections to CSV
        files["summary.csv"] = df.to_csv(index=False)  # Serialize panel summary to CSV
        st.download_button("⬇️ Download results (.zip)", dc.make_zip(files), file_name=f"deblurdet_{prefix}.zip", mime="application/zip", key=f"dlb_{prefix}")  # Download button


# ============================================================================ modes
st.title("🔍 DeblurDet – does restoring a blurred photo help object detection?")  # Main app title
st.caption("Compare restoration models (ours and pretrained) and detectors on the same image, with class and confidence for every box.")  # Subtitle
mode = st.radio("Mode", ["📷 Your image", "🗂️ Test-set browser", "🌀 Blur playground", "📦 Batch", "ℹ️ About & results"], horizontal=True, label_visibility="collapsed")  # Mode tabs

if mode == "📷 Your image":  # Single uploaded or camera-captured photo mode
    src = st.radio("Image source", ["Upload a photo", "Take a photo with the camera"], horizontal=True)  # Input source selector
    data = None  # Raw image bytes
    if src.startswith("Upload"):  # File upload branch
        up = st.file_uploader("Drop a (preferably motion-blurred) photo", type=["jpg", "jpeg", "png", "webp", "bmp"])  # File uploader
        data = up.getvalue() if up else None  # Read uploaded bytes
    else:  # Camera capture branch
        cam = st.camera_input("Take a picture")  # Browser camera widget
        data = cam.getvalue() if cam else None  # Read captured bytes
    if data is None:  # Prompt user when no image has been provided yet
        st.info("Upload or capture an image to start. Try a handheld shot of a street with moving people or vehicles. "  # Usage hint 1
                "No photo at hand? Use the **Test-set browser** or the **Blur playground**.")  # Usage hint 2
    else:  # Decode, resize, and run analysis dashboard
        try:  # Guard against corrupt image uploads
            img = dc.resize_max(dc.decode_image(data), max_side)  # Decode bytes and cap long side
            render(img, "own")  # Render full analysis dashboard
        except Exception as e:  # Display decode/processing error
            st.error(f"Could not process the image: {e}")  # Show error message

elif mode == "🗂️ Test-set browser":  # Interactive browser over prepared test split
    try:  # Load test items if prepared dataset exists
        items = get_test_items()  # Fetch test items with blur terciles
    except (Exception, SystemExit):  # SystemExit from missing data
        st.error("The test set is not available. Run `prepare` and `pseudo-labels --split test` first (data/ must exist in this folder).")  # Missing data notice
        st.stop()  # Halt page rendering
    a, b = st.columns([1, 2])  # Layout blur-severity filter and image slider
    ter = a.radio("Blur severity", ["all", "heavy", "medium", "light"], horizontal=True)  # Tercile filter
    pool = [it for it in items if ter == "all" or it["tercile"] == ter]  # Filter test items by selected tercile
    if "tb_idx" not in st.session_state:  # Initialize 1-based test browser index in session state
        st.session_state.tb_idx = 1  # Start at first image
    st.session_state.tb_idx = int(min(max(1, st.session_state.tb_idx), len(pool)))  # Clamp index to filtered pool size
    if a.button("🎲 Random image"):  # Pick a random image from the active blur pool
        st.session_state.tb_idx = random.randint(1, len(pool))  # Update session index
    idx = b.slider(f"Image number (1–{len(pool)})", 1, len(pool), key="tb_idx")  # Image index slider
    it = pool[idx - 1]  # Fetch selected test item
    blur, sharp, gt = dc.load_test_item(it)  # Load blurred frame, sharp frame, and reference boxes
    blur_s, sharp_s = dc.resize_max(blur, max_side), dc.resize_max(sharp, max_side)  # Resize pair to max_side
    names = eng.names(dmap["base"])  # Get class names from base detector
    c1, c2 = st.columns([1, 2])  # Display sharp reference frame beside explanation
    c1.image(dc.draw_reference(sharp_s, gt, names), width="stretch",  # Draw sharp frame with reference boxes
             caption=f"Sharp frame with the {len(gt)} reference objects (YOLOv8m) · blur: {it['tercile']} · PSNR(blurred, sharp) = {it['blur_psnr']:.1f} dB")  # Caption
    c2.info("The reference boxes come from a stronger detector run on the **sharp** frame. Each panel below shows how many of them "  # Explain evaluation
            "that detector can still find when it only sees the **blurred** image (or a restored version of it).")  # Continue explanation
    render(blur_s, f"test{it['id']}", gt=gt, sharp=sharp_s)  # Render restoration & detection dashboard

elif mode == "🌀 Blur playground":  # Synthetic linear motion blur stress-test mode
    st.caption("Create motion blur on a sharp photo and see how each model reacts. Note: this is *synthetic linear* blur, unlike the "  # Caveat line 1
               "one-second averaged blur in SloMoBlur, so the models may behave differently.")  # Caveat line 2
    src = st.radio("Sharp image", ["Upload a sharp photo", "Use a sharp test frame"], horizontal=True)  # Source choice
    sharp0 = None  # Sharp source image
    if src.startswith("Upload"):  # Upload custom sharp photo
        up = st.file_uploader("Sharp photo", type=["jpg", "jpeg", "png", "webp", "bmp"], key="pg_up")  # Uploader widget
        if up:  # Decode uploaded image when present
            sharp0 = dc.decode_image(up.getvalue())  # Decode bytes to RGB
    else:  # Pick a sharp frame from the test set
        try:  # Guard against missing test dataset
            items = get_test_items()  # Load test items
            n = st.number_input("Test frame number", 1, len(items), 1)  # Frame index selector
            sharp0 = dc.load_test_item(items[int(n) - 1])[1]  # Load sharp frame
        except (Exception, SystemExit):  # Show error if test data is absent
            st.error("The test set is not available in this folder.")  # Error banner
    if sharp0 is not None:  # Apply synthetic blur and render analysis when sharp image is ready
        sharp0 = dc.resize_max(sharp0, max_side)  # Cap resolution to max_side
        a, b = st.columns(2)  # Place length and angle sliders side-by-side
        length = a.slider("Blur length (px)", 3, 101, 31, 2)  # Motion kernel length slider
        angle = b.slider("Blur angle (degrees)", 0, 180, 0, 5)  # Motion angle slider
        blurred = dc.motion_blur(sharp0, length, angle)  # Convolve sharp image with synthetic motion PSF
        c1, c2 = st.columns(2)  # Show sharp vs synthetically blurred preview
        c1.image(sharp0, caption="Sharp original", width="stretch")  # Display sharp original
        c2.image(blurred, caption=f"Synthetic motion blur (length {length}, angle {angle}°)", width="stretch")  # Display blurred image
        render(blurred, "play", sharp=sharp0)  # Run restoration & detection dashboard on synthetic blur
    else:  # Prompt user when no sharp image is selected
        st.info("Choose a sharp image to start.")  # Info prompt

elif mode == "📦 Batch":  # Multi-image batch evaluation mode
    files = st.file_uploader("Upload several photos", type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True)  # Multi-file uploader
    if files and st.button(f"Run on {len(files)} image(s)"):  # Run batch processing when clicked
        vlist = [vmap[k] for k in sel_v]  # Resolve selected restoration variants
        dlist = [dmap[k] for k in sel_d]  # Resolve selected detectors
        rows, prog = [], st.progress(0.0)  # Initialize results list and progress bar
        for i, f in enumerate(files[:30]):  # Process up to 30 uploaded images
            try:  # Decode and resize image, skipping unreadable files
                img = dc.resize_max(dc.decode_image(f.getvalue()), max_side)  # Decode and resize
            except Exception:  # Ignore corrupt file
                continue  # Skip to next uploaded file
            for v in vlist:  # Restore image with each selected variant
                try:  # Catch per-variant errors
                    im, ms = eng.restore(img, v)  # Run restoration
                except Exception as e:  # Report error and continue
                    st.error(f"{f.name} / {v.label}: {e}")  # Show error
                    continue  # Skip to next variant
                for d in dlist:  # Run each selected detector on restored image
                    fd = dc.filter_dets(eng.detect(im, d), conf)  # Filter detections by conf
                    rows.append(dict(image=f.name, variant=v.label, detector=d.label, objects=len(fd),  # Append batch row
                                     mean_conf=round(float(fd[:, 4].mean()), 3) if len(fd) else 0.0, ms=round(ms)))  # Mean conf & latency
            prog.progress((i + 1) / min(len(files), 30))  # Update progress bar
        if rows:  # Display summary table, chart, and CSV download when results exist
            df = pd.DataFrame(rows)  # Build DataFrame
            st.dataframe(df, hide_index=True, width="stretch")  # Show batch table
            st.bar_chart(df.groupby(["variant", "detector"])["objects"].mean().unstack())  # Plot mean object count
            st.download_button("⬇️ Download table (.csv)", df.to_csv(index=False), file_name="batch_results.csv", mime="text/csv")  # CSV download
    elif not files:  # Prompt user when no files are uploaded
        st.info("Upload up to 30 images; the table lists detections and mean confidence for every variant and detector.")  # Info prompt

else:  # About & results summary tab
    st.subheader("What this project found")  # Key findings heading
    st.markdown(  # Render project summary bullet points
        "- **Motion blur is costly:** on the test set, YOLOv8s drops from **0.645 to 0.257 mAP@0.5** and recall from **0.92 to 0.35**.\n"  # Finding 1
        "- **Our deblurring models do not help:** DeblurDet / NAFNet-16 / U-Net stay within +0.06 dB of the blurred input – the *change heat-maps* show why.\n"  # Finding 2
        "- **Adapting the detector does:** YOLOv8s fine-tuned on blurred images reaches **0.383 mAP@0.5 and 0.70 recall**; the same recipe on sharp images does not (0.182).\n"  # Finding 3
        "- **Likely reason:** each blurred image averages about a second of video, while the sharp reference is a single frame – objects in it can be nearly invisible in the blurred image.\n"  # Finding 4
        "- **Caveats:** only 4 test scenes, pseudo-labels instead of human labels, a specialist detector (worse on sharp images)."  # Finding 5
    )  # End findings markdown
    sp = config.results_dir() / "test" / "summary.csv"  # Path to local test evaluation summary CSV
    if sp.exists():  # Display local test evaluation results table and chart if present
        d = pd.read_csv(sp)  # Load summary.csv
        d = d[d.subset == "all"][["label", "mAP50", "mAP50_95", "recall", "precision", "fp_per_img", "psnr"]]  # Filter overall metrics
        st.markdown("##### Test-set results (from your own evaluation run)")  # Table subheading
        st.dataframe(d.round(3), hide_index=True, width="stretch")  # Show rounded results table
        st.bar_chart(d.set_index("label")["mAP50"])  # Bar chart of mAP50 per method
    figs = config.results_dir() / "figures"  # Path to generated report figures directory
    if figs.exists():  # Display any saved PNG figures inside an expander
        with st.expander("Figures from the evaluation"):  # Collapsible figures gallery
            for p in sorted(figs.glob("*.png")):  # Iterate over all PNG plots
                st.image(str(p), caption=p.name, width="stretch")  # Display figure
    st.subheader("Suggested talk track for the live demo")  # Demo walkthrough heading
    st.markdown(  # Render numbered demo walkthrough script
        "1. *Test-set browser, a heavy-blur image:* the sharp frame has many objects; the blurred image hides most of them.\n"  # Step 1
        "2. *Off-the-shelf row:* DeblurDet and NAFNet panels look identical to the original – open the heat-maps: almost no change.\n"  # Step 2
        "3. *Pretrained NAFNet column:* it does change the image visibly – compare its detections (it may or may not help).\n"  # Step 3
        "4. *Fine-tuned detector row:* magenta boxes are objects only the fine-tuned detector finds; compare *Found k/N*.\n"  # Step 4
        "5. *Blur playground / your own photo:* try synthetic blur or an upload; use the sharpness score as a router between the two detectors."  # Step 5
    )  # End talk track markdown
