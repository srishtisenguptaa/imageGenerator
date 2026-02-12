import streamlit as st
from huggingface_hub import InferenceClient
from PIL import Image
import io

# 1. SETUP
client = InferenceClient(api_key=st.secrets["HF_TOKEN"])

st.set_page_config(page_title="Pro Img2Img Studio", layout="wide")
st.title("🖼️ Image-to-Image Studio")

# 2. SIDEBAR CONTROLS
with st.sidebar:
    st.header("Control Panel")
    model_id = st.selectbox("Model", ["stabilityai/stable-diffusion-xl-refiner-1.0", "timbrooks/instruct-pix2pix"])
    
    # Strength is crucial for Img2Img
    strength = st.slider("Transformation Strength", 0.0, 1.0, 0.5, help="0 = original image, 1 = completely new image")
    
    st.info("Upload a base image in the main area to get started!")

# 3. MAIN UI LAYOUT
col1, col2 = st.columns(2)

with col1:
    st.subheader("Source Image")
    uploaded_file = st.file_uploader("Upload a sketch or photo", type=["png", "jpg", "jpeg"])
    if uploaded_file:
        input_image = Image.open(uploaded_file)
        st.image(input_image, caption="Base Image", use_container_width=True)

with col2:
    st.subheader("Generated Result")
    prompt = st.text_area("What should the AI change?", placeholder="Turn this sketch into a photorealistic mountain landscape...")
    
    if st.button("Transform ✨", use_container_width=True):
     if not uploaded_file or not prompt:
        st.warning("Please provide both an image and a prompt.")
     else:
        with st.spinner("Reimagining your image..."):
            try:
                # 1. Convert PIL image to Bytes (Required for HF API)
                img_byte_arr = io.BytesIO()
                input_image.save(img_byte_arr, format='PNG')
                img_bytes = img_byte_arr.getvalue()

                # 2. Call the API with explicit parameters
                # Use a more reliable general Img2Img model if refiner fails
                # Call the Image-to-Image API with a provider that supports it
                # 2. Call the API with a specific provider that supports Img2Img
                output_image = client.image_to_image(
                    image=img_bytes,
                    prompt=prompt,
                    model="black-forest-labs/FLUX.2-klein-4B", # Base model is more reliable for Img2Img than Refiner
                    strength=strength
                )
                
                # 3. Success Display
                st.image(output_image, caption="Result", use_container_width=True)
                
            except Exception as e:
                # This will now print the SPECIFIC error (e.g., "Model Overloaded" or "404")
                st.error(f"Detailed Error: {str(e)}")