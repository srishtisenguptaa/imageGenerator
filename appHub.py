import streamlit as st
from huggingface_hub import InferenceClient
from PIL import Image
import io

# 1. SETUP: Fetching the token from Streamlit Secrets
# Make sure your secrets.toml or Streamlit Cloud dashboard has HF_TOKEN defined
try:
    HF_TOKEN = st.secrets["HF_TOKEN"]
    client = InferenceClient(api_key=HF_TOKEN)
except Exception as e:
    st.error("HF_TOKEN not found in secrets! Please check your configuration.")
    st.stop()

# 2. APP UI & CONFIGURATION
st.set_page_config(page_title="AI Art Studio", page_icon="🎨", layout="centered")

st.title("🎨 AI Image Generator")
st.markdown("Enter a detailed prompt below to generate an image using **FLUX.1** via Hugging Face.")

# Model selection - FLUX.1-schnell is currently one of the best for speed and quality
MODEL_ID = "black-forest-labs/FLUX.1-schnell"

with st.sidebar:
    st.header("🎨 Generation Settings")
    
    # Model Swapper
    model_choice = st.selectbox("Choose Engine", [
        "black-forest-labs/FLUX.1-schnell",
        "stabilityai/stable-diffusion-xl-base-1.0",
        "runwayml/stable-diffusion-v1-5"
    ])
    
    # Aspect Ratio
    ratio = st.radio("Aspect Ratio", ["1:1", "16:9", "9:16"], horizontal=True)
    
    # Advanced Options Accordion
    with st.expander("Advanced Tweaks"):
        steps = st.slider("Inference Steps", 1, 50, 25)
        guidance = st.slider("Guidance Scale (Prompt Adherence)", 1.0, 20.0, 7.5)
        seed = st.number_input("Seed (0 for random)", value=0, step=1)

    st.divider()
    if st.button("Clear History"):
        st.session_state.history = []

# 3. USER INPUT
prompt = st.text_area(
    "Describe your image:", 
    placeholder="A serene landscape of a floating island with waterfalls, digital art style...",
    height=150
)

# 4. GENERATION LOGIC
if st.button("Generate Magic ✨", use_container_width=True):
    if not prompt:
        st.warning("Please enter a prompt first!")
    else:
        with st.spinner("Refining pixels... this usually takes 5-10 seconds."):
            try:
                # Call the Inference API
                # text_to_image returns a PIL Image object
                image = client.text_to_image(
                    prompt,
                    model=MODEL_ID
                )

                # 5. DISPLAY AND DOWNLOAD
                st.success("Generation complete!")
                st.image(image, use_container_width=True, caption=f"Prompt: {prompt}")

                # Prepare image for download
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                byte_im = buf.getvalue()

                st.download_button(
                    label="Download Image",
                    data=byte_im,
                    file_name="generated_art.png",
                    mime="image/png",
                )

            except Exception as e:
                # Handle potential API errors (e.g., Model overloaded, Invalid Token)
                if "401" in str(e):
                    st.error("Invalid HF_TOKEN. Please check your Hugging Face settings.")
                elif "503" in str(e):
                    st.error("Model is currently loading or busy. Please try again in a moment.")
                else:
                    st.error(f"An error occurred: {e}")

# Footer
st.divider()
st.caption("Powered by Hugging Face Inference API | FLUX.1")