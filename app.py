import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import json
import os
import base64
from PIL import Image

# 1. Page Configuration
st.set_page_config(
    page_title="Plant Doctor — AI Leaf Diagnostic",
    page_icon="🌱",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Initialize Session State
if "scan_count" not in st.session_state:
    st.session_state.scan_count = 0
if "diagnosis_result" not in st.session_state:
    st.session_state.diagnosis_result = None
if "last_file_id" not in st.session_state:
    st.session_state.last_file_id = None

# Base64 Image Loader for Local Assets
def get_image_base64(file_path):
    if os.path.exists(file_path):
        ext = file_path.split('.')[-1].lower()
        mime_type = "image/png" if ext == "png" else "image/jpeg"
        with open(file_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
            return f"data:{mime_type};base64,{encoded}"
    return None

farmer_b64 = get_image_base64("farmer.png")

# Leaf Characteristic Check (Color & Texture Heuristic)
def has_leaf_characteristics(pil_img: Image.Image) -> tuple[bool, str]:
    """
    Checks basic foliage/leaf characteristics:
    1. Presence of green/plant-like or earthy leaf hues.
    2. Sufficient visual texture/detail (rejects flat solid colors or blank screens).
    """
    rgb = np.asarray(pil_img.resize((160, 160)).convert("RGB"), dtype=np.float32)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # Green foliage pixels: green noticeably stronger than red and blue
    green_mask = (g > r + 10) & (g > b + 6) & (g > 35)
    # Warm/senescent/diseased leaf pixels (olive, yellow-green, brownish-green)
    foliage_tone_mask = ((g >= r - 15) & (g >= b - 10) & (g > 45) & (r > 35))

    foliage_ratio = float(np.mean(green_mask | foliage_tone_mask))

    # Edge / texture density via horizontal and vertical gradients
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_activity = float((np.mean(gx) + np.mean(gy)) / 2.0)

    if foliage_ratio < 0.12 and edge_activity < 4.0:
        return False, "No leaf colors or leaf texture detected in the image."
    if foliage_ratio < 0.08:
        return False, "The image does not show typical leaf or plant characteristics."
    if edge_activity < 2.0:
        return False, "The image appears too plain or lacks leaf vein/surface detail."

    return True, "Leaf characteristics detected."

# 2. Custom CSS & Sliding Sidebar Styling
st.markdown("""
    <style>
    /* Hide Default Streamlit Branding while KEEPING the Sidebar Toggle Button */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none !important;}
    div[data-testid="stDecoration"] {display: none !important;}
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Prominent Green Sidebar Open/Close Toggle Button */
    [data-testid="collapsedControl"], button[kind="headerNoPadding"] {
        background-color: #2e7d32 !important;
        color: #ffffff !important;
        border-radius: 10px !important;
        margin: 8px !important;
        box-shadow: 0 4px 12px rgba(46, 125, 50, 0.35) !important;
        transition: transform 0.2s ease !important;
    }
    [data-testid="collapsedControl"]:hover, button[kind="headerNoPadding"]:hover {
        transform: scale(1.08) !important;
        background-color: #1b5e20 !important;
    }

    /* Smooth Sliding Animation for Sidebar */
    section[data-testid="stSidebar"] {
        transition: transform 0.4s cubic-bezier(0.16, 1, 0.3, 1), width 0.4s ease !important;
    }
    .sidebar-slide {
        animation: slideInLeft 0.5s cubic-bezier(0.16, 1, 0.3, 1);
    }
    @keyframes slideInLeft {
        0% { transform: translateX(-30px); opacity: 0; }
        100% { transform: translateX(0); opacity: 1; }
    }

    /* Bright Curved Rectangle Header Box */
    .bright-header-box {
        background: linear-gradient(135deg, #ffffff 0%, #e8f5e9 55%, #f1f8e9 100%);
        border: 2px solid #81c784;
        border-radius: 26px;
        padding: 18px 28px;
        margin-bottom: 22px;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 18px;
        box-shadow: 0 12px 32px rgba(76, 175, 80, 0.18), inset 0 0 24px rgba(255, 255, 255, 0.95);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .bright-header-box:hover {
        transform: translateY(-3px);
        box-shadow: 0 16px 38px rgba(76, 175, 80, 0.26), inset 0 0 24px rgba(255, 255, 255, 1);
    }

    /* Ultra-Sharp Compact Circular Logo */
    .logo-circle {
        width: 76px;
        height: 76px;
        border-radius: 50%;
        background: #ffffff;
        border: 3px solid #1b5e20;
        padding: 2px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        box-shadow: 0 4px 12px rgba(27, 94, 32, 0.25);
        transform: translateZ(0);
    }
    .logo-circle img {
        width: 100%;
        height: 100%;
        border-radius: 50%;
        object-fit: cover;
        object-position: center 15%;
        image-rendering: -webkit-optimize-contrast;
        image-rendering: high-quality;
        backface-visibility: hidden;
        transform: translateZ(0);
    }

    .header-text-group {
        text-align: left;
    }
    .header-brand-title {
        font-size: 2.15rem;
        font-weight: 800;
        color: #1b5e20;
        line-height: 1.15;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-brand-sub {
        font-size: 0.98rem;
        font-weight: 600;
        color: #2e7d32;
        margin-top: 4px;
    }

    /* Bright High-Visibility "How Does It Work?" Section */
    .how-title-wrapper {
        text-align: center;
        margin-bottom: 14px;
    }
    .how-section-title {
        display: inline-block;
        background: linear-gradient(135deg, #2e7d32 0%, #43a047 100%);
        color: #ffffff !important;
        font-size: 1.15rem;
        font-weight: 700;
        padding: 7px 22px;
        border-radius: 999px;
        letter-spacing: 0.2px;
        box-shadow: 0 4px 14px rgba(46, 125, 50, 0.28);
    }
    .step-card {
        background: linear-gradient(180deg, #ffffff 0%, #f1f8e9 100%);
        border: 2px solid #a5d6a7;
        border-radius: 16px;
        padding: 16px;
        text-align: center;
        height: 100%;
        box-shadow: 0 6px 16px rgba(46, 125, 50, 0.08);
        transition: all 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        cursor: pointer;
    }
    .step-card:hover {
        transform: translateY(-6px) scale(1.02);
        border-color: #2e7d32;
        background: #ffffff;
        box-shadow: 0 12px 26px rgba(46, 125, 50, 0.18);
    }
    .step-title {
        font-weight: 800;
        font-size: 1.0rem;
        color: #1b5e20;
        margin-bottom: 6px;
    }
    .step-desc {
        font-size: 0.88rem;
        font-weight: 500;
        color: #334155;
        line-height: 1.4;
    }

    /* Side-by-Side Tabs */
    button[data-baseweb="tab"] {
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        padding: 12px 24px !important;
        border-radius: 12px 12px 0 0 !important;
    }

    /* Diagnostic Result Cards */
    .card-container {
        border-radius: 18px;
        padding: 24px;
        margin-top: 14px;
        transition: all 0.35s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.08);
        text-align: center;
    }
    .card-container:hover {
        transform: translateY(-5px);
        box-shadow: 0 16px 32px rgba(0, 0, 0, 0.14);
    }
    .card-healthy {
        background: linear-gradient(145deg, #e8f5e9 0%, #c8e6c9 100%);
        border: 2px solid #2e7d32;
    }
    .card-infected {
        background: linear-gradient(145deg, #ffebee 0%, #ffcdd2 100%);
        border: 2px solid #c62828;
    }
    .card-warning {
        background: linear-gradient(145deg, #fff8e1 0%, #ffecb3 100%);
        border: 2px solid #ef6c00;
    }
    .verdict-pill {
        display: inline-block;
        padding: 8px 24px;
        border-radius: 50px;
        font-size: 1.4rem;
        font-weight: 900;
        letter-spacing: 1.2px;
        color: #ffffff;
        margin-bottom: 14px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    .verdict-pill-healthy {
        background: linear-gradient(135deg, #2e7d32 0%, #1b5e20 100%);
    }
    .verdict-pill-unhealthy {
        background: linear-gradient(135deg, #d32f2f 0%, #b71c1c 100%);
    }
    .verdict-pill-warning {
        background: linear-gradient(135deg, #f57c00 0%, #e65100 100%);
    }
    .result-subdetail {
        font-size: 1.12rem;
        font-weight: 700;
        margin-bottom: 12px;
        line-height: 1.35;
    }
    .healthy-text { color: #1b5e20; }
    .infected-text { color: #b71c1c; }
    .warning-text { color: #e65100; }

    .confidence-box {
        background: rgba(255, 255, 255, 0.75);
        border-radius: 12px;
        padding: 10px 14px;
        font-size: 1.02rem;
        font-weight: 600;
        color: #1e293b;
        display: inline-block;
    }
    .confidence-badge {
        display: inline-block;
        background: linear-gradient(135deg, #1976d2 0%, #0d47a1 100%);
        color: white;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 700;
        margin-left: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Load Neural Network & Class Mapping
@st.cache_resource
def load_model_and_labels():
    model_path = "model/tomato_model.h5"
    labels_path = "model/class_indices.json"

    if not os.path.exists(model_path) or not os.path.exists(labels_path):
        return None, None

    loaded_model = tf.keras.models.load_model(model_path)
    with open(labels_path, "r") as f:
        class_indices = json.load(f)
    return loaded_model, class_indices

model, class_indices = load_model_and_labels()

# 4. Sliding Sidebar: Scan Stats, AI Research & Supported Categories
with st.sidebar:
    st.markdown('<div class="sidebar-slide">', unsafe_allow_html=True)

    st.markdown("### 📊 Session Overview")
    st.metric("Completed Scans", st.session_state.scan_count)

    st.markdown("---")

    st.markdown("### 🔬 Further Research")
    st.caption("Explore treatment options and plant care guidance with Gemini AI.")
    st.link_button("Open Gemini AI", "https://gemini.google.com", use_container_width=True)

    st.markdown("---")

    with st.expander("🌿 Supported Categories"):
        if class_indices:
            for _, name in sorted(class_indices.items(), key=lambda x: int(x[0])):
                clean_name = name.replace("Tomato___", "").replace("_", " ")
                st.markdown(f"- **{clean_name}**")

    st.markdown('</div>', unsafe_allow_html=True)

# 5. Bright Curved Header Box
logo_html = f'<img src="{farmer_b64}" alt="Plant Doctor Logo">' if farmer_b64 else '<span style="font-size:2rem;">🌱</span>'

st.markdown(f"""
    <div class="bright-header-box">
        <div class="logo-circle">
            {logo_html}
        </div>
        <div class="header-text-group">
            <div class="header-brand-title">Plant Doctor</div>
            <div class="header-brand-sub">AI Leaf Disease Diagnostic Assistant</div>
        </div>
    </div>
""", unsafe_allow_html=True)

# 6. Bright Interactive "How Does It Work?" Section
st.markdown('<div class="how-title-wrapper"><div class="how-section-title">How Does It Work?</div></div>', unsafe_allow_html=True)
h_col1, h_col2, h_col3 = st.columns(3, gap="medium")

with h_col1:
    st.markdown("""
        <div class="step-card">
            <div class="step-title">1. Upload or Capture</div>
            <div class="step-desc">Select a leaf photo from your device or snap one with your camera.</div>
        </div>
    """, unsafe_allow_html=True)

with h_col2:
    st.markdown("""
        <div class="step-card">
            <div class="step-title">2. Click Diagnosis</div>
            <div class="step-desc">Press the Diagnosis button to run the neural network on your leaf image.</div>
        </div>
    """, unsafe_allow_html=True)

with h_col3:
    st.markdown("""
        <div class="step-card">
            <div class="step-title">3. View Results</div>
            <div class="step-desc">See whether the leaf is healthy or affected along with confidence scores.</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# 7. Main Image Input (Upload Photo or Take Photo) & Diagnosis Flow
if model is None:
    st.error("Model or class index files not found. Please ensure `model/tomato_model.h5` and `model/class_indices.json` exist.")
else:
    tab1, tab2 = st.tabs(["📤 Upload Photo", "📷 Take Photo"])

    uploaded_file = None
    with tab1:
        file_input = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"], key="uploader")
        if file_input is not None:
            uploaded_file = file_input

    with tab2:
        camera_input = st.camera_input("Take a photo of a leaf", key="camera")
        if camera_input is not None:
            uploaded_file = camera_input

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        current_file_id = f"{uploaded_file.name}_{len(file_bytes)}_{hash(file_bytes)}"

        # Reset stored result when a new image is uploaded/captured
        if st.session_state.last_file_id != current_file_id:
            st.session_state.last_file_id = current_file_id
            st.session_state.diagnosis_result = None

        st.markdown("##### 🖼️ Uploaded Leaf Image")
        img_display = Image.open(uploaded_file).convert("RGB")
        st.image(img_display, use_container_width=True)

        # Diagnosis Button shown after image upload
        diagnose_clicked = st.button("🩺 Diagnosis", type="primary", use_container_width=True)

        if diagnose_clicked:
            with st.spinner("Analyzing leaf image..."):
                leaf_ok, leaf_reason = has_leaf_characteristics(img_display)

                img = img_display.resize((224, 224))
                img_array = image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0)
                img_array /= 255.0

                predictions = model.predict(img_array)
                pred_idx = int(np.argmax(predictions[0]))
                confidence = float(np.max(predictions[0]) * 100)

                raw_label = class_indices[str(pred_idx)]
                disease_name = raw_label.replace("Tomato___", "").replace("_", " ")
                is_healthy = "healthy" in raw_label.lower()

                probs_list = [
                    (class_indices[str(i)].replace("Tomato___", "").replace("_", " "), float(p))
                    for i, p in enumerate(predictions[0])
                ]

                if not leaf_ok:
                    status_type = "not_a_leaf"
                elif confidence < 40.0:
                    status_type = "low_confidence"
                else:
                    status_type = "healthy" if is_healthy else "unhealthy"

                st.session_state.diagnosis_result = {
                    "status_type": status_type,
                    "reason": leaf_reason,
                    "disease_name": disease_name,
                    "confidence": confidence,
                    "probs": probs_list,
                }
                st.session_state.scan_count += 1

        # Display result only after clicking Diagnosis
        result = st.session_state.diagnosis_result
        if result is not None:
            st.markdown("##### 📋 Diagnostic Report")

            if result["status_type"] == "not_a_leaf":
                st.markdown(f"""
                    <div class="card-container card-warning">
                        <div class="verdict-pill verdict-pill-warning">
                            🍃 NOT A LEAF
                        </div>
                        <div class="result-subdetail warning-text">
                            This image does not appear to show a leaf. {result['reason']}
                        </div>
                        <div class="confidence-box">
                            Please upload or capture a clear photo of a plant leaf.
                        </div>
                    </div>
                """, unsafe_allow_html=True)

            elif result["status_type"] == "low_confidence":
                st.markdown(f"""
                    <div class="card-container card-warning">
                        <div class="verdict-pill verdict-pill-warning">
                            ⚠️ LOW CONFIDENCE ({result['confidence']:.2f}%)
                        </div>
                        <div class="result-subdetail warning-text">
                            Confidence score is less than 40%. Please re-upload a new image with better quality.
                        </div>
                        <div class="confidence-box">
                            Tip: Use bright, even lighting, focus closely on the leaf, and avoid blur or shadows.
                        </div>
                    </div>
                """, unsafe_allow_html=True)

            elif result["status_type"] == "healthy":
                st.markdown(f"""
                    <div class="card-container card-healthy">
                        <div class="verdict-pill verdict-pill-healthy">
                            ✅ HEALTHY
                        </div>
                        <div class="result-subdetail healthy-text">
                            No disease detected — {result['disease_name']}
                        </div>
                        <div class="confidence-box">
                            Confidence: <b>{result['confidence']:.2f}%</b>
                            <span class="confidence-badge">High Assurance</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown(f"""
                    <div class="card-container card-infected">
                        <div class="verdict-pill verdict-pill-unhealthy">
                            🚨 UNHEALTHY
                        </div>
                        <div class="result-subdetail infected-text">
                            Detected Condition: {result['disease_name']}
                        </div>
                        <div class="confidence-box">
                            Confidence: <b>{result['confidence']:.2f}%</b>
                            <span class="confidence-badge">Action Recommended</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("📊 Class Probability Breakdown"):
                for cat_name, prob in result["probs"]:
                    st.progress(prob, text=f"{cat_name}: {prob * 100:.2f}%")
