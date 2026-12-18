
"""
AI Image Recognition App
Classifies images into 1,000 ImageNet categories using
Vision Transformer and ResNet-50 models from Hugging Face.

Runs locally after the first model download.
No API key needed.
"""

import streamlit as st
from PIL import Image
from transformers import pipeline


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Image Recognition",
    page_icon="🖼️",
    layout="wide"
)


# ==================================================
# 2. CUSTOM CSS - COLORFUL UI
# ==================================================

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background: linear-gradient(
        135deg,
        #12002f 0%,
        #25105c 45%,
        #092b52 100%
    );
    color: #ffffff;
}

/* MAIN TITLE */

.main-title {
    font-size: 46px;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(
        90deg,
        #ff66c4,
        #a78bfa,
        #38bdf8,
        #5eead4
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-top: 15px;
    margin-bottom: 10px;
}

/* SUBTITLE */

.subtitle {
    text-align: center;
    color: #d8caff;
    font-size: 17px;
    margin-bottom: 30px;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #190b3c,
        #241052,
        #102d55
    );
    border-right: 1px solid #7048c8;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #e9d5ff;
}

/* HEADINGS */

h1, h2, h3 {
    color: #e9d5ff;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(
        90deg,
        #9333ea,
        #ec4899,
        #06b6d4
    );
    color: white;
    border: none;
    border-radius: 14px;
    height: 50px;
    font-size: 17px;
    font-weight: bold;
    width: 100%;
    transition: 0.3s ease;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #ec4899,
        #8b5cf6
    );
    color: white;
    transform: translateY(-3px);
    box-shadow: 0 5px 20px #9333ea88;
}

/* METRIC CARDS */

div[data-testid="stMetric"] {
    background: linear-gradient(
        135deg,
        #32145f,
        #173e70
    );
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #9b70ed;
    box-shadow: 0 5px 15px #00000033;
}

div[data-testid="stMetricValue"] {
    color: #67e8f9;
    font-weight: bold;
}

div[data-testid="stMetricLabel"] {
    color: #f0abfc;
}

/* FILE UPLOADER */

div[data-testid="stFileUploader"] {
    background: linear-gradient(
        135deg,
        #291452,
        #143d65
    );
    padding: 20px;
    border-radius: 18px;
    border: 1px dashed #c084fc;
}

/* INPUT BOXES */

.stTextInput input,
.stTextArea textarea {
    background-color: #201044;
    color: white;
    border: 1px solid #8b5cf6;
    border-radius: 12px;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
}

.stTabs [data-baseweb="tab"] {
    background: #32145f;
    color: #ffffff;
    border-radius: 10px;
    padding: 10px 20px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(
        90deg,
        #9333ea,
        #ec4899
    );
    color: white;
}

/* PROGRESS BAR */

.stProgress > div > div > div {
    background: linear-gradient(
        90deg,
        #ec4899,
        #a78bfa,
        #22d3ee
    );
}

/* IMAGE PREVIEW */

div[data-testid="stImage"] {
    border-radius: 20px;
    overflow: hidden;
    border: 2px solid #a78bfa;
    box-shadow: 0 5px 25px #9333ea55;
}

/* EXPANDER */

div[data-testid="stExpander"] {
    background: #26134c;
    border: 1px solid #8b5cf6;
    border-radius: 14px;
}

/* DIVIDER */

hr {
    border-color: #7544b9;
}

/* ALERTS */

div[data-testid="stAlert"] {
    border-radius: 14px;
}

/* RADIO BUTTONS */

.stRadio label {
    color: #e9d5ff !important;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #c4b5fd;
    padding: 20px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. MODEL CONFIGURATION
# ==================================================

MODELS = {
    "ViT Base (Google)": "google/vit-base-patch16-224",
    "ResNet-50 (Microsoft)": "microsoft/resnet-50",
}


# ==================================================
# 4. LOAD CLASSIFICATION MODEL
# ==================================================

@st.cache_resource(
    show_spinner="Loading AI model. Please wait..."
)
def load_classifier(model_id: str):

    return pipeline(
        "image-classification",
        model=model_id
    )


# ==================================================
# 5. SIDEBAR SETTINGS
# ==================================================

st.sidebar.title("⚙️ Settings")

st.sidebar.markdown("---")

st.sidebar.subheader("🤖 AI Model")

model_name = st.sidebar.selectbox(
    "Choose Model",
    list(MODELS.keys())
)

st.sidebar.markdown("---")

st.sidebar.subheader("🎯 Predictions")

top_k = st.sidebar.slider(
    "Number of Predictions",
    1,
    10,
    5
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Models are trained on ImageNet "
    "with 1,000 everyday object categories."
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "🖼️ AI Image Recognition | Powered by Hugging Face"
)


# ==================================================
# 6. MAIN PAGE HEADER
# ==================================================

st.markdown(
    '<div class="main-title">🖼️ AI Image Recognition</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Discover the world through Artificial Intelligence.
        Upload an image or take a photo to identify objects.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# 7. IMAGE INPUT SECTION
# ==================================================

st.subheader("📸 Upload Your Image")

tab_upload, tab_camera = st.tabs(
    ["📁 Upload Image", "📷 Camera"]
)

image = None

with tab_upload:

    st.write("Choose an image from your device.")

    file = st.file_uploader(
        "Upload your image",
        type=["jpg", "jpeg", "png", "webp", "bmp"]
    )

    if file:

        try:

            image = Image.open(file).convert("RGB")

        except Exception:

            st.error("Unable to read the uploaded image.")

            image = None


with tab_camera:

    st.write("Take a picture using your camera.")

    photo = st.camera_input(
        "Take a Picture"
    )

    if photo:

        image = Image.open(photo).convert("RGB")


# ==================================================
# 8. IMAGE PREVIEW
# ==================================================

if image is not None:

    st.divider()

    st.subheader("👁️ Image Preview")

    col1, col2, col3 = st.columns([1, 2, 1])

    with col2:

        st.image(
            image,
            caption="Your Uploaded Image",
            use_container_width=True
        )

    st.caption(
        f"Image Dimensions: {image.width} × {image.height} pixels"
    )


    # ==================================================
    # 9. RECOGNIZE IMAGE BUTTON
    # ==================================================

    st.markdown("---")

    if st.button("🔍 Recognize Image", type="primary"):

        try:

            classifier = load_classifier(
                MODELS[model_name]
            )

            with st.spinner(
                "🤖 AI is analyzing your image..."
            ):

                results = classifier(
                    image,
                    top_k=top_k
                )


            # ==================================================
            # 10. BEST PREDICTION
            # ==================================================

            best = results[0]

            st.success(
                "✅ Image Recognition Completed Successfully!"
            )

            st.divider()

            st.subheader("🏆 Best Prediction")

            st.markdown(
                f"""
                <div style="
                    background: linear-gradient(
                        135deg,
                        #7c3aed,
                        #db2777,
                        #0891b2
                    );
                    padding: 30px;
                    border-radius: 22px;
                    text-align: center;
                    box-shadow: 0 8px 30px #9333ea66;
                ">

                    <h2 style="color:white;">
                        🏆 {best['label']}
                    </h2>

                    <h1 style="
                        color:#ffffff;
                        font-size:48px;
                    ">
                        {best['score'] * 100:.2f}%
                    </h1>

                    <p style="color:#fce7f3;">
                        AI Model Confidence Score
                    </p>

                </div>
                """,
                unsafe_allow_html=True
            )


            # ==================================================
            # 11. ALL PREDICTIONS
            # ==================================================

            st.divider()

            st.subheader("📊 All Predictions")

            st.write(
                f"Top {top_k} predictions generated by the AI model."
            )

            for i, r in enumerate(results, 1):

                st.markdown(
                    f"""
                    <div style="
                        background: linear-gradient(
                            100deg,
                            #32145f,
                            #173e70
                        );
                        padding: 15px;
                        border-radius: 14px;
                        border-left: 5px solid #ec4899;
                        margin-bottom: 10px;
                    ">

                        <span style="
                            color:#f0abfc;
                            font-size:18px;
                            font-weight:bold;
                        ">
                            {i}. {r['label']}
                        </span>

                        <span style="
                            float:right;
                            color:#67e8f9;
                            font-weight:bold;
                        ">
                            {r['score'] * 100:.2f}%
                        </span>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.progress(
                    float(r["score"])
                )


            # ==================================================
            # 12. RECOGNITION STATISTICS
            # ==================================================

            st.divider()

            st.subheader("📈 Recognition Statistics")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Total Predictions",
                    len(results)
                )

            with col2:

                st.metric(
                    "Top Confidence",
                    f"{best['score'] * 100:.2f}%"
                )

            with col3:

                st.metric(
                    "Image Width",
                    f"{image.width}px"
                )


        except Exception as e:

            st.error(
                f"Error during image recognition: {e}"
            )


# ==================================================
# 13. EMPTY STATE
# ==================================================

else:

    st.info(
        "👆 Upload an image or use the camera to get started."
    )

    st.markdown(
        """
        <div style="
            background:linear-gradient(
                135deg,
                #32145f,
                #173e70
            );
            padding:35px;
            border-radius:20px;
            text-align:center;
            border:1px dashed #c084fc;
            box-shadow:0 5px 20px #00000033;
        ">

            <h1 style="color:#e9d5ff;">
                🖼️ AI Image Recognition
            </h1>

            <p style="color:#c4b5fd;">
                Your image preview and AI predictions
                will appear here.
            </p>

            <h2 style="color:#67e8f9;">
                Upload • Analyze • Recognize
            </h2>

        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 14. FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        🖼️ <b>AI Image Recognition</b>
        <br><br>
        Built using Python, Streamlit and Hugging Face
        <br>
        Powered by Vision Transformer (ViT) and ResNet-50
        <br><br>
        <small>Artificial Intelligence Image Classification</small>
    </div>
    """,
    unsafe_allow_html=True
)
