# ============================================================
# app.py  (Traffic Sign Recognition Web App - FINAL)
#
# Purpose:
#   Streamlit web app with 3 tabs:
#     1. Upload Image     -> predict class + confidence + top-3
#     2. Webcam Real-time -> live classification via WebRTC
#     3. Model Info       -> accuracy, curves, confusion matrix,
#                            and class descriptions (Chinese + code)
#
# Display:
#   Each class shows BOTH:
#     - Chinese name (from class_names_cn.json)
#     - Original code (class_xxx from dataset)
#
# Fix (v2):
#   - All JSON/TXT file reads/writes use encoding="utf-8"
#     (Windows default cp1252 cannot decode Chinese chars)
#
# Run:
#   python -m streamlit run src/app.py
#   Open http://localhost:8501 in Edge/Chrome
# ============================================================

import os
import json
import numpy as np
import streamlit as st
from PIL import Image
import cv2
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# ---- Config ----
MODEL_PATH = "models/traffic_sign_mobilenetv2.h5"
LABEL_MAP_PATH = "dataset/label_map.json"
CLASS_NAMES_CN_PATH = "dataset/class_names_cn.json"
IMG_SIZE = (64, 64)

# WebRTC ICE servers (STUN) for browser <-> server connection
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


# --------------------------------------------
# Load model + label maps (cached)
# --------------------------------------------
@st.cache_resource
def load_all():
    """
    Load model + label maps once (cached by Streamlit).
    Returns:
        model        - Keras model
        class_names  - list of class codes (class_xxx) sorted by index
        cn_names     - dict {class_code: chinese_name}
    """
    # Load trained model (cached)
    model = load_model(MODEL_PATH)

    # Read label_map.json with UTF-8 (avoid cp1252 error)
    with open(LABEL_MAP_PATH, encoding="utf-8") as f:
        name_to_idx = json.load(f)

    # Invert {class_name: index} -> {index: class_name}
    idx_to_name = {v: k for k, v in name_to_idx.items()}
    class_names = [idx_to_name[i] for i in sorted(idx_to_name.keys())]

    # Read Chinese names with UTF-8 (critical on Windows!)
    if os.path.exists(CLASS_NAMES_CN_PATH):
        with open(CLASS_NAMES_CN_PATH, encoding="utf-8") as f:
            cn_names = json.load(f)
    else:
        cn_names = {}

    return model, class_names, cn_names


def preprocess_image(pil_img):
    """Resize + convert to array + normalize 0-1."""
    img = pil_img.resize(IMG_SIZE, Image.BILINEAR)
    arr = img_to_array(img) / 255.0
    return arr


# --------------------------------------------
# Video processor for Webcam (WebRTC)
# --------------------------------------------
class TrafficSignProcessor(VideoProcessorBase):
    def __init__(self):
        self.model, self.class_names, self.cn_names = load_all()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Process each webcam frame: classify + draw result."""
        img = frame.to_ndarray(format="bgr24")

        # Crop 1:1 center region -> resize to model input
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2
        side = min(w, h) // 2
        crop = img[max(cy - side, 0):cy + side, max(cx - side, 0):cx + side]
        crop_resized = cv2.resize(crop, IMG_SIZE)

        # BGR -> RGB + normalize
        rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB) / 255.0
        batch = np.expand_dims(rgb, axis=0)
        probs = self.model.predict(batch, verbose=0)[0]

        # Pick top class
        pred_idx = int(np.argmax(probs))
        pred_code = self.class_names[pred_idx]
        pred_cn = self.cn_names.get(pred_code, pred_code)
        conf = float(probs[pred_idx]) * 100

        # Draw result box + label (Chinese + code + confidence)
        cv2.rectangle(img, (cx - side, cy - side), (cx + side, cy + side),
                      (0, 255, 0), 2)
        label = f"{pred_cn} ({pred_code}) {conf:.1f}%"
        cv2.putText(img, label, (cx - side, max(cy - side - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return av.VideoFrame.from_ndarray(img, format="bgr24")


# --------------------------------------------
# UI: Main app
# --------------------------------------------
def main():
    st.set_page_config(
        page_title="Traffic Sign Recognition",
        page_icon="🚦",
        layout="wide",
    )
    st.title("🚦 Traffic Sign Recognition (10 Classes)")
    st.caption("Transfer Learning with MobileNetV2 | Test accuracy: 95.07%")

    # Load model + mappings (cached)
    model, class_names, cn_names = load_all()

    # 3 Tabs
    tab1, tab2, tab3 = st.tabs(
        ["📤 Upload Image", "📷 Webcam Real-time", "ℹ️ Model Info"]
    )

    # ============================================
    # TAB 1: Upload Image
    # ============================================
    with tab1:
        st.subheader("Upload a traffic sign image")
        uploaded = st.file_uploader(
            "Choose an image (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded is not None:
            # Open uploaded image as RGB
            pil_img = Image.open(uploaded).convert("RGB")
            col1, col2 = st.columns([1, 1])

            with col1:
                st.image(pil_img, caption="Uploaded Image", width=300)

            with col2:
                st.write("### Prediction")
                with st.spinner("Classifying..."):
                    arr = preprocess_image(pil_img)
                    batch = np.expand_dims(arr, axis=0)
                    probs = model.predict(batch, verbose=0)[0]

                    pred_idx = int(np.argmax(probs))
                    pred_code = class_names[pred_idx]
                    pred_cn = cn_names.get(pred_code, pred_code)
                    conf = float(probs[pred_idx]) * 100

                # Show result with color-coded confidence
                result_text = (
                    f"**{pred_cn}** ({pred_code}) — confidence: {conf:.1f}%"
                )
                if conf >= 80:
                    st.success(result_text)
                elif conf >= 50:
                    st.warning(result_text)
                else:
                    st.error(result_text)

                # Top-3 probabilities (Chinese + code)
                st.write("### Top-3 Probabilities")
                top3 = np.argsort(probs)[-3:][::-1]
                for i in top3:
                    cls_code = class_names[i]
                    cls_cn = cn_names.get(cls_code, cls_code)
                    st.write(
                        f"- **{cls_cn}** ({cls_code}): {probs[i]*100:.2f}%"
                    )
                    st.progress(float(probs[i]))

    # ============================================
    # TAB 2: Webcam Real-time
    # ============================================
    with tab2:
        st.subheader("Real-time Webcam")
        st.write(
            "Point your camera at a traffic sign. "
            "The model classifies the center region."
        )
        webrtc_streamer(
            key="traffic-sign-webcam",
            video_processor_factory=TrafficSignProcessor,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

    # ============================================
    # TAB 3: Model Info
    # ============================================
    with tab3:
        st.subheader("Model Information")

        # Show architecture (static text, from build_model.py)
        st.write("### Architecture")
        st.code(
            "MobileNetV2 (frozen, imagenet weights)  -> 2,257,984 params\n"
            "  -> GlobalAveragePooling2D\n"
            "  -> Dense(128, relu)                    -> 163,968 params\n"
            "  -> Dropout(0.3)\n"
            "  -> Dense(10, softmax)                  -> 1,290 params\n"
            "Total params: 2,423,242\n"
            "Trainable:    165,258"
        )

        # Performance metrics (from train.py output)
        st.write("### Performance")
        col1, col2, col3 = st.columns(3)
        col1.metric("Test Accuracy", "95.07%")
        col2.metric("Test Loss", "0.1521")
        col3.metric("Classes", "10")

        # Training curves
        if os.path.exists("output/training_curves.png"):
            st.write("### Training Curves")
            st.image("output/training_curves.png")

        # Confusion matrix heatmap
        if os.path.exists("output/confusion_matrix.png"):
            st.write("### Confusion Matrix")
            st.image("output/confusion_matrix.png")

        # Classification report (read with UTF-8)
        if os.path.exists("output/classification_report.txt"):
            st.write("### Classification Report")
            with open("output/classification_report.txt", encoding="utf-8") as f:
                st.code(f.read())

        # Class descriptions table (Chinese + code)
        st.write("### Class Descriptions")
        rows = [
            {"Class Code": c, "中文名": cn_names.get(c, c)}
            for c in class_names
        ]
        st.table(rows)


if __name__ == "__main__":
    main()