from pathlib import Path

import joblib
import streamlit as st

st.set_page_config(page_title="Spam Detector", page_icon="📩", layout="centered")

MODEL_PATH = Path(__file__).parent / "models" / "spam_model.joblib"


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


artifact = load_artifact()
model = artifact["model"]
threshold = artifact["threshold"]

st.title("📩 SMS Spam Detector")
st.caption("A beginner NLP project: TF-IDF + Naive Bayes trained on the SMS Spam Collection.")

examples = {
    "Spam example": "WINNER!! You have won a free prize. Call now to claim your reward",
    "Normal example": "Hey, are we meeting at 6 today? Let me know",
    "OTP example": "Your OTP for the transaction is 482913. Do not share it with anyone",
}

choice = st.selectbox("Try an example (optional)", ["-- write your own --"] + list(examples))
default_text = examples.get(choice, "")

text = st.text_area("Paste an SMS message", value=default_text, height=150)

if st.button("Check message", use_container_width=True):
    if not text.strip():
        st.info("Please enter a message first.")
    else:
        score = model.predict_proba([text])[0, 1]
        if score >= threshold:
            st.error("🚨 **Likely SPAM**")
        else:
            st.success("✅ **Looks normal (HAM)**")
        st.metric("Spam score", f"{score:.0%}")
        st.progress(min(float(score), 1.0))

st.divider()
st.caption(
    "Trained on English SMS data, so it may be less accurate on Hinglish or other languages. "
    "Learning project, not a production spam filter."
)