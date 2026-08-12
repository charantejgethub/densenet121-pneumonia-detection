import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

from PIL import Image, ImageDraw, ImageFont
from io import BytesIO

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.densenet import preprocess_input


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Chest X-Ray Pneumonia Detection",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* Main background */
    .stApp {
        background-color: #0e1117;
    }

    /* Main title */
    .main-title {
        font-size: 42px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #a7b0be;
        font-size: 17px;
        margin-bottom: 30px;
    }

    /* Result cards */
    .result-card {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        margin: 10px 0 25px 0;
        border: 1px solid rgba(255,255,255,0.1);
    }

    .normal-card {
        background: linear-gradient(
            135deg,
            rgba(25, 135, 84, 0.20),
            rgba(25, 135, 84, 0.05)
        );
    }

    .pneumonia-card {
        background: linear-gradient(
            135deg,
            rgba(220, 53, 69, 0.20),
            rgba(220, 53, 69, 0.05)
        );
    }

    .result-title {
    font-size: 30px;
    font-weight: 700;
    display: inline-block;
    margin-bottom: 8px;
    }

    .result-confidence {
    font-size: 18px;
    color: #c7cbd1;
    }

    /* Section titles */
    .section-title {
        font-size: 26px;
        font-weight: 650;
        margin-top: 20px;
        margin-bottom: 15px;
    }

    /* Info cards */
    .info-card {
        background-color: #161b22;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #30363d;
        margin-bottom: 15px;
    }

    .info-label {
        color: #8b949e;
        font-size: 14px;
    }

    .info-value {
        font-size: 18px;
        font-weight: 600;
        margin-top: 3px;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #8b949e;
        font-size: 13px;
        padding: 25px 0;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_pneumonia_model():

    model = load_model(
        "final_densenet121_pneumonia_functional.keras"
    )

    return model


model = load_pneumonia_model()


# ============================================================
# GRAD-CAM MODEL
# ============================================================

last_conv_layer = model.get_layer(
    "conv5_block16_concat"
)

grad_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=[
        last_conv_layer.output,
        model.output
    ]
)


# ============================================================
# IMAGE SIZE
# ============================================================

IMG_SIZE = 224


# ============================================================
# PREPROCESS IMAGE
# ============================================================

def preprocess_image(image):

    # PIL → NumPy
    img = np.array(image)

    # Grayscale → RGB
    if img.ndim == 2:

        img = cv2.cvtColor(
            img,
            cv2.COLOR_GRAY2RGB
        )

    # RGBA → RGB
    elif img.shape[-1] == 4:

        img = cv2.cvtColor(
            img,
            cv2.COLOR_RGBA2RGB
        )

    # Keep original image
    original = img.copy()

    # Resize for DenseNet121
    img = cv2.resize(
        img,
        (IMG_SIZE, IMG_SIZE)
    )

    # Float32
    img = img.astype(np.float32)

    # DenseNet121 preprocessing
    img = preprocess_input(img)

    # Batch dimension
    input_tensor = np.expand_dims(
        img,
        axis=0
    )

    return original, input_tensor


# ============================================================
# PREDICTION
# ============================================================

def predict_xray(input_tensor):

    probability = model.predict(
        input_tensor,
        verbose=0
    )[0][0]

    # 1 = Pneumonia
    # 0 = Normal

    if probability >= 0.5:

        prediction = "PNEUMONIA"
        confidence = probability

    else:

        prediction = "NORMAL"
        confidence = 1 - probability

    return prediction, probability, confidence


# ============================================================
# GRAD-CAM
# ============================================================

def generate_gradcam(
    input_tensor,
    original
):

    # --------------------------------------------------------
    # Forward pass + gradient target
    # --------------------------------------------------------

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            input_tensor,
            training=False
        )

        # Explain Pneumonia probability
        loss = predictions[:, 0]

    # --------------------------------------------------------
    # Gradients
    # --------------------------------------------------------

    grads = tape.gradient(
        loss,
        conv_outputs
    )

    # --------------------------------------------------------
    # Average gradients
    # --------------------------------------------------------

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    # Remove batch dimension
    conv_outputs = conv_outputs[0]

    # --------------------------------------------------------
    # Weighted feature maps
    # --------------------------------------------------------

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_grads,
        axis=-1
    )

    # --------------------------------------------------------
    # ReLU
    # --------------------------------------------------------

    heatmap = tf.maximum(
        heatmap,
        0
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    heatmap = heatmap.numpy()

    # --------------------------------------------------------
    # Resize heatmap to original image
    # --------------------------------------------------------

    heatmap = cv2.resize(
        heatmap,
        (
            original.shape[1],
            original.shape[0]
        )
    )

    # --------------------------------------------------------
    # Convert heatmap to RGB color
    # --------------------------------------------------------

    heatmap_uint8 = np.uint8(
        255 * heatmap
    )

    # OpenCV creates a BGR color image
    heatmap_color = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    # BGR → RGB
    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # Overlay
    # --------------------------------------------------------

    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap_color,
        0.4,
        0
    )

    return heatmap_color, overlay


# ============================================================
# CREATE DOWNLOAD IMAGE
# ============================================================

def create_combined_image(
    original,
    heatmap,
    overlay
):

    # Convert arrays to PIL
    original_pil = Image.fromarray(
        original
    ).convert("RGB")

    heatmap_pil = Image.fromarray(
        heatmap
    ).convert("RGB")

    overlay_pil = Image.fromarray(
        overlay
    ).convert("RGB")

    # Make same height
    height = min(
        original_pil.height,
        heatmap_pil.height,
        overlay_pil.height
    )

    def resize_height(img, height):

        ratio = height / img.height

        width = int(
            img.width * ratio
        )

        return img.resize(
            (width, height)
        )

    original_pil = resize_height(
        original_pil,
        height
    )

    heatmap_pil = resize_height(
        heatmap_pil,
        height
    )

    overlay_pil = resize_height(
        overlay_pil,
        height
    )

    # Gap between images
    gap = 20

    total_width = (
        original_pil.width
        + heatmap_pil.width
        + overlay_pil.width
        + gap * 2
    )

    combined = Image.new(
        "RGB",
        (total_width, height),
        "white"
    )

    x = 0

    combined.paste(
        original_pil,
        (x, 0)
    )

    x += original_pil.width + gap

    combined.paste(
        heatmap_pil,
        (x, 0)
    )

    x += heatmap_pil.width + gap

    combined.paste(
        overlay_pil,
        (x, 0)
    )

    return combined


# ============================================================
# CONVERT IMAGE TO BYTES
# ============================================================

def image_to_bytes(image):

    buffer = BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">
        🫁 Chest X-Ray Pneumonia Detection
    </div>

    <div class="subtitle">
        DenseNet121 Transfer Learning + Grad-CAM Explainability
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🧠 Model Information")

    st.markdown(
        """
        **Architecture**

        DenseNet121

        **Pretraining**

        ImageNet

        **Input Size**

        224 × 224 × 3

        **Task**

        Binary Classification

        **Classes**

        Normal / Pneumonia

        **Fine-Tuning**

        Last 30 DenseNet121 layers

        **Validation Accuracy**

        94.05%

        **Explainability**

        Grad-CAM

        **Grad-CAM Layer**

        `conv5_block16_concat`
        """
    )

    st.divider()

    st.subheader("⚙️ Controls")

    if st.button(
        "🔄 Reset / Clear",
        use_container_width=True
    ):

        st.session_state.clear()

        st.rerun()


# ============================================================
# UPLOADER
# ============================================================

st.markdown(
    '<div class="section-title">📤 Upload Chest X-Ray</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=[
        "jpg",
        "jpeg",
        "png"
    ],
    help="Upload a JPG, JPEG, or PNG chest X-ray."
)


# ============================================================
# MAIN PROCESSING
# ============================================================

if uploaded_file is not None:

    # --------------------------------------------------------
    # Open uploaded image
    # --------------------------------------------------------

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    original, input_tensor = preprocess_image(
        image
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction, probability, confidence = predict_xray(
        input_tensor
    )

    # --------------------------------------------------------
    # Grad-CAM
    # --------------------------------------------------------

    heatmap, overlay = generate_gradcam(
        input_tensor,
        original
    )

    # --------------------------------------------------------
    # Combined image
    # --------------------------------------------------------

    combined = create_combined_image(
        original,
        heatmap,
        overlay
    )

    # ========================================================
    # RESULT CARD
    # ========================================================

    if prediction == "PNEUMONIA":

        card_class = "pneumonia-card"

        icon = "⚠️"

    else:

        card_class = "normal-card"

        icon = "✅"


    st.markdown(
    f"""
    <div class="result-card {card_class}">
        <span class="result-title">{icon} {prediction}</span>
        <br>
        <span class="result-confidence">
            Model confidence: {confidence:.2%}
        </span>
    </div>
    """,
    unsafe_allow_html=True
)


    # ========================================================
    # METRICS
    # ========================================================

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Prediction",
            prediction
        )

    with col2:

        st.metric(
            "Pneumonia Probability",
            f"{probability:.2%}"
        )

    with col3:

        st.metric(
            "Model Confidence",
            f"{confidence:.2%}"
        )


    # ========================================================
    # PROBABILITY BARS
    # ========================================================

    st.markdown(
        '<div class="section-title">📊 Class Probabilities</div>',
        unsafe_allow_html=True
    )

    normal_probability = 1 - probability

    col1, col2 = st.columns(2)

    with col1:

        st.write(
            f"**NORMAL — {normal_probability:.2%}**"
        )

        st.progress(
            float(normal_probability)
        )

    with col2:

        st.write(
            f"**PNEUMONIA — {probability:.2%}**"
        )

        st.progress(
            float(probability)
        )


    # ========================================================
    # VISUALIZATION
    # ========================================================

    st.markdown(
        '<div class="section-title">🔥 Grad-CAM Visualization</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.image(
            original,
            caption="Original X-Ray",
            use_container_width=True
        )

    with col2:

        # IMPORTANT:
        # This is now the RGB heatmap
        st.image(
            heatmap,
            caption="RGB Grad-CAM Heatmap",
            use_container_width=True
        )

    with col3:

        st.image(
            overlay,
            caption="Grad-CAM Overlay",
            use_container_width=True
        )


    # ========================================================
    # DOWNLOAD SECTION
    # ========================================================

    st.markdown(
        '<div class="section-title">⬇️ Download Results</div>',
        unsafe_allow_html=True
    )

    overlay_bytes = image_to_bytes(
        Image.fromarray(overlay)
    )

    heatmap_bytes = image_to_bytes(
        Image.fromarray(heatmap)
    )

    combined_bytes = image_to_bytes(
        combined
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.download_button(
            label="⬇️ Download Heatmap",
            data=heatmap_bytes,
            file_name="gradcam_heatmap.png",
            mime="image/png",
            use_container_width=True
        )

    with col2:

        st.download_button(
            label="⬇️ Download Overlay",
            data=overlay_bytes,
            file_name="gradcam_overlay.png",
            mime="image/png",
            use_container_width=True
        )

    with col3:

        st.download_button(
            label="⬇️ Download Complete Result",
            data=combined_bytes,
            file_name="pneumonia_gradcam_result.png",
            mime="image/png",
            use_container_width=True
        )


    # ========================================================
    # INTERPRETATION
    # ========================================================

    st.markdown(
        '<div class="section-title">🔎 Interpretation</div>',
        unsafe_allow_html=True
    )

    if prediction == "PNEUMONIA":

        st.warning(
            f"""
            The model predicts **PNEUMONIA** with
            **{confidence:.2%} confidence**.

            The Grad-CAM visualization highlights the
            regions that contributed most strongly to the
            model's Pneumonia prediction.
            """
        )

    else:

        st.success(
            f"""
            The model predicts **NORMAL** with
            **{confidence:.2%} confidence**.

            The Grad-CAM visualization shows the regions
            that contributed to the model's Pneumonia score.
            """
        )


    # ========================================================
    # DISCLAIMER
    # ========================================================

    st.info(
        """
        ⚠️ **Important:** This application is an AI research/
        educational project and is not a medical diagnostic tool.
        Predictions and Grad-CAM visualizations should not be used
        as a substitute for evaluation by a qualified medical
        professional.
        """
    )


else:

    # ========================================================
    # EMPTY STATE
    # ========================================================

    st.markdown(
        """
        <div class="info-card">

        ### 🫁 Get Started

        Upload a chest X-ray image above to:

        - 🔍 Detect **Normal / Pneumonia**
        - 📊 View class probabilities
        - 🔥 Generate an RGB Grad-CAM heatmap
        - 🖼️ View the Grad-CAM overlay
        - ⬇️ Download the visualization

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">

    DenseNet121 • Transfer Learning • Grad-CAM

    </div>
    """,
    unsafe_allow_html=True
)