from pathlib import Path
from threading import Lock
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import streamlit as st
import torch
import yaml
from ultralytics import YOLO

from insect_detection import decode_image, detect_image, discover_checkpoints, sample_images


st.set_page_config(page_title="Insect Vision | YOLOv12", page_icon="🌿", layout="wide")
st.markdown("""
<style>
    .block-container {max-width: 1320px; padding-top: 2.2rem; padding-bottom: 3rem;}
    [data-testid="stSidebar"] {border-right: 1px solid #dfe7e1;}
    [data-testid="stSidebar"] h2 {font-size: 1.15rem;}
    [data-testid="stMetric"] {
        background: #fff; border: 1px solid #dfe7e1;
        border-radius: 14px; padding: 15px 20px;
    }
    [data-testid="stMetricLabel"] {color: #62746c;}
    [data-testid="stFileUploader"] {border-radius: 12px;}
    h1 {font-weight: 650; letter-spacing: -0.045em; padding-bottom: .35rem;}
    h2, h3 {letter-spacing: -0.025em;}
    .brand-line {
        display: flex; align-items: center; gap: 10px; color: #486258;
        font-size: .75rem; font-weight: 650; letter-spacing: .14em;
        margin-bottom: .45rem;
    }
    .brand-dot {width: 8px; height: 8px; background: #198267; border-radius: 50%;}
    .version-tag {
        border: 1px solid #cbded3; color: #24634b; background: #eaf3ed;
        border-radius: 999px; padding: 3px 9px; letter-spacing: .02em; font-size: .68rem;
    }
    .empty-result {
        min-height: 220px; aspect-ratio: var(--image-ratio, 1); box-sizing: border-box;
        display: flex; flex-direction: column; align-items: center;
        justify-content: center; text-align: center; border: 1px dashed #cbd8d0;
        border-radius: 12px; background: #f8faf8; color: #64766c; padding: 25px;
    }
    .empty-result .target {font-size: 2.7rem; color: #739685; margin-bottom: 12px;}
    .empty-result strong {color: #2b4b3c; font-size: 1rem; font-weight: 550;}
    .empty-result p {font-size: .85rem; max-width: 250px; margin: 8px 0 0;}
    @media (max-width: 768px) {
        .block-container {padding-top: 1.2rem;}
        .empty-result {min-height: 220px;}
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False, max_entries=2)
def load_model(path: str, modified_ns: int):
    # A lock keeps shared cached YOLO predictors safe across Streamlit sessions.
    return YOLO(path), Lock()


@st.cache_data(show_spinner=False)
def examples():
    return sample_images(ROOT)


def display_class_name(name: str) -> str:
    return {
        "Green-weevil": "Green weevil",
        "Oriental-fruit-fly": "Oriental fruit fly",
        "rice_leaf_hopper": "Rice leafhopper",
    }.get(name, name)


checkpoints = discover_checkpoints(ROOT)
st.markdown(
    '<div class="brand-line"><span class="brand-dot"></span>INSECT VISION'
    '<span class="version-tag">YOLOv12</span></div>', unsafe_allow_html=True,
)
st.title("Insect detection")
st.caption("Identify insects in your images, review detections, and export the results.")
if not checkpoints:
    st.error("No trained model found. Run train_yolov12.ipynb to create a weights/best.pt checkpoint.")
    st.stop()

with st.sidebar:
    st.subheader("Detection settings")
    st.caption("Choose a model and fine-tune the results.")
    choice = st.selectbox(
        "Model", list(range(len(checkpoints))),
        format_func=lambda index: checkpoints[index].label, key="checkpoint",
    )
    checkpoint = checkpoints[choice]
    if checkpoint.smoke_test:
        st.warning("This model was trained for a short pipeline test. Its results do not represent final model quality.")
    else:
        st.caption(f"Trained for {checkpoint.epochs} epochs")
    confidence = st.slider(
        "Confidence threshold", 0.05, 0.95, 0.25, 0.05, key="confidence",
        help="Increase this to keep only higher-confidence detections.",
    )
    cuda_available = torch.cuda.is_available()
    devices = ["GPU", "CPU"] if cuda_available else ["CPU"]
    selected_device = st.selectbox("Processing device", devices, key="device")
    device = 0 if selected_device == "GPU" else "cpu"
    if selected_device == "GPU":
        st.caption(torch.cuda.get_device_name(0))
    st.divider()
    with st.expander("Advanced settings"):
        image_size = st.select_slider("Inference resolution", options=[512, 640, 960], value=640, key="image_size")
        iou = st.slider(
            "Overlap threshold (IoU)", 0.10, 0.90, 0.45, 0.05, key="iou",
            help="Lower values suppress more overlapping detection boxes.",
        )
    names = yaml.safe_load((ROOT / "data.yaml").read_text(encoding="utf-8"))["names"]
    class_names = list(names.values()) if isinstance(names, dict) else list(names)
    with st.expander("Species filter", expanded=False):
        selected_classes = st.multiselect(
            "Species to detect", class_names, default=class_names,
            format_func=display_class_name, key="classes",
        )
    class_ids = [index for index, name in enumerate(class_names) if name in selected_classes]
    with st.expander("Model details"):
        st.write(f"YOLOv12 · {len(class_names)} species")
        st.caption(checkpoint.path.parent.parent.name)
        st.warning("Validation and test annotations cover only 3 of 6 species. Evaluation scores do not measure all species.")

st.caption("01 / IMAGE INPUT")
mode = st.radio("Image source", ["Upload an image", "Try an example"], horizontal=True, key="input_mode")
image_data = None
image_name = "image"
if mode == "Upload an image":
    upload = st.file_uploader("Upload a JPG, PNG, or WEBP image", type=["jpg", "jpeg", "png", "webp"], key="image_upload")
    if upload is not None:
        image_data = upload.getvalue()
        image_name = Path(upload.name).stem
else:
    samples = examples()
    if samples:
        sample_name = st.selectbox("Example image", list(samples), format_func=display_class_name, key="sample")
        image_data = samples[sample_name].read_bytes()
        image_name = samples[sample_name].stem
    else:
        st.info("No example images are available. Upload an image to continue.")

if image_data is None:
    st.caption("Choose an image above, or try an example to explore the detector.")
    st.stop()

try:
    image = decode_image(image_data)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

stamp = checkpoint.path.stat().st_mtime_ns
fingerprint = hashlib.sha256(image_data + json.dumps(
    [str(checkpoint.path), stamp, confidence, iou, image_size, device, class_ids], sort_keys=True,
).encode()).hexdigest()
if not class_ids:
    st.warning("Select at least one species before running detection.")

if st.button("Run detection", type="primary", key="detect", disabled=not class_ids):
    try:
        with st.spinner("Analyzing image…"):
            model, lock = load_model(str(checkpoint.path), stamp)
            if list(model.names.values()) != class_names:
                raise ValueError("Model classes do not match this dataset. Select a model trained on the current dataset.")
            result = detect_image(
                model, lock, image, confidence=confidence, iou=iou,
                image_size=image_size, device=device, class_ids=class_ids,
            )
            st.session_state["detection_result"] = {"fingerprint": fingerprint, **result}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        st.error("GPU memory is full. Reduce the inference resolution to 512 or select CPU.")
    except Exception as exc:
        st.error(f"Detection failed: {exc}")

saved_result = st.session_state.get("detection_result")
current = saved_result if saved_result and saved_result["fingerprint"] == fingerprint else None
st.caption("02 / DETECTION RESULTS")
before, after = st.columns(2, gap="medium")
with before:
    with st.container(border=True):
        st.subheader("Original image")
        st.image(image, width="stretch")
        st.caption(f"{image.width:,} × {image.height:,} px")
with after:
    with st.container(border=True):
        st.subheader("Detection preview")
        if current is None:
            st.markdown(
                f'<div class="empty-result" style="--image-ratio: {image.width} / {image.height}">'
                '<div class="target" aria-hidden="true">◎</div>'
                '<strong>Ready to analyze</strong>'
                '<p>Select Run detection to display the results here.</p></div>',
                unsafe_allow_html=True,
            )
        else:
            st.image(current["image"], width="stretch")

if current is not None:
    table = current["table"]
    count, species, duration = st.columns(3)
    count.metric("Insects detected", f"{len(table):,}")
    species.metric("Species found", f"{table['class_name'].nunique():,}")
    duration.metric("Processing time", f"{current['elapsed_ms'] / 1000:.2f} s")
    if table.empty:
        st.info("No insects matched the selected species and confidence threshold. Try lowering the threshold or using a clearer image.")
    else:
        st.subheader("Detection details")
        visible = table[["class_name", "confidence"]].copy()
        visible["class_name"] = visible["class_name"].map(display_class_name)
        visible["confidence"] = visible["confidence"] * 100
        st.dataframe(
            visible, hide_index=True, width="stretch",
            column_config={
                "class_name": st.column_config.TextColumn("Species"),
                "confidence": st.column_config.NumberColumn("Confidence", format="%.1f%%"),
            },
        )
        with st.expander("Bounding box coordinates"):
            st.dataframe(table, hide_index=True, width="stretch")
    png_col, csv_col = st.columns(2)
    with png_col:
        st.download_button("Download annotated image", current["png"], f"{image_name}_detected.png", "image/png", key="download_png", width="stretch")
    with csv_col:
        st.download_button("Download CSV", current["csv"], f"{image_name}_detections.csv", "text/csv", key="download_csv", width="stretch")
