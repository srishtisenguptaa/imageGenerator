import streamlit as st
from google import genai
from google.genai import types
from PIL import Image
import io

# 1. SETUP: Replace with your actual key from https://aistudio.google.com/app/apikey
API_KEY = "AIzaSyBe-oYZSVplay8ea3XSfCfbiw_ZGhQmF8E" 
client = genai.Client(api_key=API_KEY)

# 2. APP UI
st.set_page_config(page_title="AI Image Studio", page_icon="🎨")
st.title("🎨 AI Image Generator")

prompt = st.text_area("Describe your image:", placeholder="A futuristic neon city...")

if st.button("Generate Magic ✨"):
    if not prompt:
        st.error("Please enter a prompt!")
    else:
        with st.spinner("Generating..."):
            try:
                # 3. CALL THE MODEL
                response = client.models.generate_images(
                    model='imagen-3',
                    prompt=prompt,
                    config=types.GenerateImagesConfig(number_of_images=1)
                )

                # 4. DISPLAY
                for result in response.generated_images:
                    image = Image.open(io.BytesIO(result.image.image_bytes))
                    st.image(image, use_container_width=True)
            except Exception as e:
                st.error(f"Error: {e}")