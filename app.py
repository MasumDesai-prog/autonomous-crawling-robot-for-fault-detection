from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Review 3 Defect Detection", page_icon="🔍", layout="wide")

MODEL_PATH = Path("runs/detect/runs/review3/weights/best.pt")
DEFAULT_IMAGE_SIZE = 640


@st.cache_resource
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def make_downloadable_image(image: Image.Image) -> BytesIO:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def main() -> None:
    st.title("Review 3 YOLOv8 Defect Detection")
    st.write("Upload an image to detect corrosion, crack, hole, leak, damp/mold/stain, and non-corroded regions.")

    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        st.stop()

    model = load_model(str(MODEL_PATH))
    class_names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))

    with st.sidebar:
        st.header("Inference settings")
        conf = st.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
        iou = st.slider("IoU threshold", min_value=0.10, max_value=0.95, value=0.45, step=0.05)
        imgsz = st.select_slider("Image size", options=[320, 480, 640, 800, 960, 1280], value=DEFAULT_IMAGE_SIZE)
        max_det = st.slider("Max detections", min_value=1, max_value=100, value=25, step=1)
        show_labels = st.checkbox("Show labels", value=True)
        show_conf = st.checkbox("Show confidence", value=True)
        st.markdown("---")
        st.write(f"Using model: `{MODEL_PATH}`")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=False,
    )

    camera_image = st.camera_input("Or capture an image with your camera")

    chosen_file = camera_image if camera_image is not None else uploaded_file

    if chosen_file is None:
        st.info("Upload or capture an image to start detection.")
        st.stop()

    image = Image.open(chosen_file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original image")
        st.image(image, use_container_width=True)

    with st.spinner("Running detection..."):
        results = model.predict(
            source=np.array(image),
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            verbose=False,
        )

    result = results[0]
    plotted = result.plot(labels=show_labels, conf=show_conf)
    annotated_image = Image.fromarray(plotted[..., ::-1])

    with col2:
        st.subheader("Detected output")
        st.image(annotated_image, use_container_width=True)

    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        st.warning("No defects detected for the current thresholds.")
    else:
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()

        rows = []
        for idx, (cls_id, score, coords) in enumerate(zip(cls_ids, confs, xyxy), start=1):
            x1, y1, x2, y2 = coords.tolist()
            rows.append(
                {
                    "Detection": idx,
                    "Class": class_names.get(cls_id, str(cls_id)),
                    "Confidence": round(float(score), 4),
                    "x1": round(float(x1), 1),
                    "y1": round(float(y1), 1),
                    "x2": round(float(x2), 1),
                    "y2": round(float(y2), 1),
                }
            )

        detections_df = pd.DataFrame(rows)
        st.subheader("Detection summary")
        st.dataframe(detections_df, use_container_width=True, hide_index=True)

        counts = detections_df["Class"].value_counts().rename_axis("Class").reset_index(name="Count")
        st.subheader("Counts by class")
        st.dataframe(counts, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download annotated image",
        data=make_downloadable_image(annotated_image),
        file_name="annotated_detection.png",
        mime="image/png",
    )


if __name__ == "__main__":
    main()
