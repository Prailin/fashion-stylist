import streamlit as st
from search import FashionSearchEngine
from PIL import Image
import tempfile
import os

st.set_page_config(page_title="AI Fashion Stylist", layout="wide")

st.title("👗 AI Fashion Similarity Search")
st.write("Upload an image to find similar fashion pieces!")

engine = FashionSearchEngine()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", width=250)

    # ✅ Save uploaded image as temp JPEG file
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    img.convert("RGB")
    img.save(tmp.name, format="JPEG")
    query_path = tmp.name

    # ✅ Run search
    results = engine.search(query_path, top_k=6)

    st.subheader("🔍 Similar Items")

    cols = st.columns(3)  # ✅ Grid view (3 per row)

    for idx, (file, score) in enumerate(results):
        with cols[idx % 3]:
            st.image(os.path.join("data/images", file), width=200)
            st.caption(f"Similarity: `{score:.4f}`")

