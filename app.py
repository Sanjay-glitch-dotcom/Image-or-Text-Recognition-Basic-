import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
st.set_page_config(
    page_title="Image Recognition App",
    page_icon="🖼️",
    layout="centered"
)
@st.cache_resource
def load_model():
    try:
        model = MobileNetV2(weights='imagenet')
        return model
    except Exception as e:
        st.error(f"Failed to load the model: {e}")
        return None
model = load_model()
st.title("Simple Image Recognition App")
st.markdown("""
Welcome! This app uses a pre-trained **MobileNetV2** Artificial Intelligence model to identify objects in images. 
Upload any picture, and the AI will tell you what it thinks it is!
""")
uploaded_file = st.file_uploader(
    "Choose an image from your computer...", 
    type=["jpg", "jpeg", "png"]
)
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        if st.button("Predict Object", type="primary"):
            if model is not None:
                with st.spinner("The AI is analyzing the image..."):
                    image_resized = image.resize((224, 224))
                    img_array = np.array(image_resized)
                    if img_array.shape[-1] == 4:
                        img_array = img_array[..., :3]
                    if len(img_array.shape) == 2:
                        img_array = np.stack((img_array,)*3, axis=-1)
                    img_array_expanded = np.expand_dims(img_array, axis=0)
                    img_preprocessed = preprocess_input(img_array_expanded)
                    predictions = model.predict(img_preprocessed)
                    decoded_predictions = decode_predictions(predictions, top=3)[0]
                    st.divider()
                    st.subheader("Prediction Results:")
                    top_prediction = decoded_predictions[0]
                    top_label = top_prediction[1].replace('_', ' ').title()
                    top_score = top_prediction[2] * 100
                    st.success(f"**Top Prediction:** {top_label} — {top_score:.1f}% confidence")
                    st.markdown("**Top-3 Predictions:**")
                    for i, (imagenet_id, label, score) in enumerate(decoded_predictions):
                        clean_label = label.replace('_', ' ').title()
                        st.write(f"{i + 1}. {clean_label} — {score * 100:.1f}%")
            else:
                st.error("Model could not be loaded. Please check your internet connection or environment.")
    except Exception as e:
        st.error(f"An error occurred while reading or processing the image. Please ensure it's a valid image file.\n\nError details: {e}")
else:
    st.info("Please upload an image file to get started.")