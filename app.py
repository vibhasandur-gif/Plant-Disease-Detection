
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

# Page configuration
st.set_page_config(
    page_title="Plant Disease Diagnosis",
    page_icon="🌿",
    layout="centered"
)

# Disease classes in the original training order
CLASS_NAMES = [
    "Apple Brown Spot",
    "Apple Normal",
    "Apple black spot"
]

MODEL_PATH = "apple_disease_cnn.keras"

# Load trained model
@st.cache_resource
def load_trained_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

model = load_trained_model()
# Website design
st.title("🌿 Plant Disease Diagnosis System")

st.markdown(
    "### AI-Based Plant Health Monitoring"
)

st.write(
    "Upload an apple leaf image to identify "
    "its possible disease using our trained CNN model."
)

st.divider()

# Image upload
uploaded_file = st.file_uploader(
    "Upload Apple Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")

    st.image(
        image,
        caption="Uploaded Apple Leaf",
        use_container_width=True
    )

    if st.button("🔍 Predict Disease", use_container_width=True):

        with st.spinner("Analyzing leaf image..."):

            # Preprocess image
            resized_image = image.resize((128, 128))

            image_array = np.array(resized_image)
            image_array = np.expand_dims(image_array, axis=0)

            # Model contains its own Rescaling(1./255) layer
            predictions = model.predict(image_array, verbose=0)

            predicted_index = int(np.argmax(predictions[0]))
            confidence = float(predictions[0][predicted_index]) * 100

            predicted_disease = CLASS_NAMES[predicted_index]

        st.success("Prediction Completed!")

        st.subheader("🌱 Diagnosis Result")

        st.markdown(f"**Predicted Disease:** {predicted_disease}")

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        st.progress(min(confidence / 100, 1.0))

        if predicted_disease == "Apple Normal":
            st.info("The model classified this leaf as Apple Normal.")
        else:
            st.warning(
                "The model detected a possible leaf disease. "
                "Consider checking the plant carefully."
            )

        st.caption(
            "This is an ML-based prediction, not a confirmed "
            "agricultural diagnosis."
        )

st.divider()

st.markdown(
    "### About This Project\n"
    "This project uses a Convolutional Neural Network (CNN) "
    "to classify apple leaf images into three categories."
)

st.caption("Student Mini Project | Machine Learning")
