from pathlib import Path
from io import StringIO
import hashlib

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

# Keep data.csv in the same folder as this file.
DATA_PATH = Path(__file__).parent / "data.csv"

st.set_page_config(page_title="AI Beauty Assistant", page_icon="💄", layout="centered")

TIPS = {
    "eyeshadow_blending": (
        "Eyeshadow blending",
        [
            "Use a clean, fluffy brush and start with a small amount of product.",
            "Blend the edge with light, short motions rather than pressing hard.",
            "Build color gradually; add more only after the first layer is blended.",
        ],
        "https://www.youtube.com/results?search_query=beginner+eyeshadow+blending+tutorial",
    ),
    "eyeliner": (
        "Eyeliner application",
        [
            "Try making several small strokes close to the lash line instead of one long stroke.",
            "Rest your elbow on a steady surface while practicing.",
            "Start with a small wing and compare both sides before adding more.",
        ],
        "https://www.youtube.com/results?search_query=beginner+easy+eyeliner+tutorial",
    ),
    "foundation_application": (
        "Foundation application",
        [
            "Apply a thin layer and blend in small sections.",
            "Use a clean tool that suits the formula, and avoid adding too much product at once.",
            "If products are separating, check whether the layers are compatible and allow skincare to settle before makeup.",
        ],
        "https://www.youtube.com/results?search_query=beginner+smooth+foundation+application+tutorial",
    ),
    "brow_application": (
        "Eyebrow application",
        [
            "Use light, short strokes and build color slowly.",
            "Use a spoolie to soften areas that look too strong.",
            "Apply less product at the front of the brows for a softer transition.",
        ],
        "https://www.youtube.com/results?search_query=beginner+natural+eyebrow+tutorial",
    ),
    "lip_application": (
        "Lip color application",
        [
            "Apply lip color in thin layers and check the edges as you go.",
            "Use a lip brush or liner for more controlled edges if you have one.",
            "Blot gently between layers if the formula builds up unevenly.",
        ],
        "https://www.youtube.com/results?search_query=beginner+lip+liner+and+lipstick+tutorial",
    ),
    "mascara_application": (
        "Mascara application",
        [
            "Wipe excess product from the wand before applying.",
            "Use a light, steady motion and allow a layer to set before adding another.",
            "Avoid pumping the wand in the tube; follow the product's hygiene and replacement guidance.",
        ],
        "https://www.youtube.com/results?search_query=beginner+mascara+application+tutorial",
    ),
}

@st.cache_resource
def train_model(csv_text: str):
    data = pd.read_csv(StringIO(csv_text))
    required = {"review_text", "technique_category"}
    if not required.issubset(data.columns):
        raise ValueError("data.csv must contain review_text and technique_category columns.")
    data = data.dropna(subset=["review_text", "technique_category"])
    data["review_text"] = data["review_text"].astype(str).str.strip()
    data["technique_category"] = data["technique_category"].astype(str).str.strip()
    data = data[(data["review_text"] != "") & (data["technique_category"] != "")]
    if len(data) < 12 or data["technique_category"].nunique() < 2:
        raise ValueError("The dataset needs at least 12 usable examples and 2 categories.")
    counts = data["technique_category"].value_counts()
    if counts.min() < 2:
        raise ValueError("Each category needs at least 2 examples for a stratified test split.")

    x_train, x_test, y_train, y_test = train_test_split(
        data["review_text"], data["technique_category"],
        test_size=0.25, random_state=42, stratify=data["technique_category"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    return model, accuracy, report, len(data), len(x_train), len(x_test)

st.title("💄 AI Beauty Assistant")
st.write("Describe a makeup technique you want help with, or add a photo as a visual reference. The prototype suggests a technique category, practical tips, and a tutorial search link.")

st.info("Classroom prototype: the text model is trained on fictional practice examples. Uploaded photos are previewed and checked for basic image quality only; this version does not identify makeup features from photos.")

if not DATA_PATH.exists():
    st.error("I can't find data.csv. Save it in the same folder as app.py.")
    st.stop()

try:
    csv_text = DATA_PATH.read_text(encoding="utf-8")
    model, accuracy, report, total_rows, train_rows, test_rows = train_model(csv_text)
except Exception as error:
    st.error(f"Dataset problem: {error}")
    st.stop()

st.subheader("1. Tell us what you want help with")
description = st.text_area(
    "Describe your makeup application question",
    placeholder="Example: My eyeshadow looks patchy and I can't blend the edges...",
    height=110,
)
uploaded_photo = st.file_uploader("2. Optional: upload a makeup photo", type=["jpg", "jpeg", "png", "webp"])

if uploaded_photo is not None:
    try:
        photo = Image.open(uploaded_photo).convert("RGB")
        st.image(photo, caption="Your uploaded photo (preview only)", use_container_width=True)
        pixels = np.asarray(photo, dtype=np.float32) / 255.0
        brightness = float(pixels.mean())
        contrast = float(pixels.std())
        st.caption(
            f"Basic photo check — average brightness: {brightness:.2f}; overall color variation: {contrast:.2f}. "
            "These values describe the image only; they do not diagnose or classify makeup."
        )
    except Exception:
        st.error("That photo could not be opened. Try a JPG or PNG image.")

if st.button("✨ Get makeup help", type="primary", use_container_width=True):
    if not description.strip():
        st.warning("Please describe a makeup technique or concern so the text model has information to analyze.")
    else:
        predicted = model.predict([description.strip()])[0]
        title, tips, tutorial_url = TIPS.get(
            predicted,
            ("General makeup practice", ["Practice with small steps and check the result in good lighting."],
             "https://www.youtube.com/results?search_query=beginner+makeup+tutorial")
        )
        st.subheader("Your suggested makeup help")
        st.markdown(f"**Suggested technique area:** {title}")
        st.write("These are learning suggestions, not a guarantee that the category is correct.")
        for tip in tips:
            st.markdown(f"- {tip}")
        st.markdown(f"[Find beginner tutorials on YouTube]({tutorial_url})")
        st.caption("Please review the suggestions and tutorial before following them. The AI can make mistakes.")

with st.expander("How the AI works"):
    st.write(
        "The app uses a TF-IDF text vectorizer and a Logistic Regression classifier. "
        "It learns patterns in the example descriptions in data.csv and predicts one makeup-technique category "
        "for the written description. The uploaded image is displayed and basic brightness/color variation are "
        "calculated, but image-based makeup recognition is not included in this first version."
    )
    st.write(
        "The dataset contains fictional classroom examples created for this prototype. "
        "It is not real customer data and does not prove real-world accuracy or demand."
    )

with st.expander("Model test results"):
    st.metric("Held-out test accuracy", f"{accuracy:.0%}")
    st.write(f"Dataset rows used: {total_rows} | Training examples: {train_rows} | Held-out test examples: {test_rows}")
    st.write("This score measures performance on a small synthetic classroom dataset only. It is not a guarantee for real users.")
    report_df = pd.DataFrame(report).transpose().round(2)
    st.dataframe(report_df, use_container_width=True)

with st.expander("Limitations and next improvements"):
    st.markdown(
        "- The training examples are synthetic and limited.\n"
        "- The text model may misclassify unusual, vague, or multi-topic descriptions.\n"
        "- The photo is not analyzed for eyeliner, foundation, eyeshadow, or other makeup details in this version.\n"
        "- Tutorial links open a YouTube search; the app does not verify or rank individual videos.\n"
        "- A future version could add a properly tested image-analysis model and a reviewed tutorial library."
    )

st.caption("Privacy: this local prototype does not save the written description or upload the photo to an external service.")
