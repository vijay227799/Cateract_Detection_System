import streamlit as st
from PIL import Image

from src.config import load_config
from src.models import load_model
from src.predict import predict_image

st.set_page_config(page_title="Cataract Detection", page_icon="👁️")
cfg = load_config()


@st.cache_resource
def get_model():
    return load_model(cfg["paths"]["checkpoint"], device="cpu")


st.title("Cataract Detection")
st.caption("Prototype for demonstration only. This is not a medical diagnosis.")

try:
    model = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

uploaded = st.file_uploader("Upload an eye image", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Upload a jpg or png image to get a prediction.")
else:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image")

    probs = predict_image(image, model, cfg["model"]["image_size"])
    label = max(probs, key=probs.get)
    cataract_pct = probs["cataract"] * 100

    if label == "cataract":
        st.error(f"Cataract detected (model confidence {probs['cataract'] * 100:.1f}%)")
    else:
        st.success(f"No cataract detected (model confidence {probs['normal'] * 100:.1f}%)")

    st.write(f"Cataract probability: **{cataract_pct:.2f}%**")
    st.progress(min(max(probs["cataract"], 0.0), 1.0), text="Cataract probability")
