import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Face Detection",
    layout="wide"
)

st.title("Face Detection App")
st.write("Detect faces in uploaded images using OpenCV.")

uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    image_array = np.array(image)

    img = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            img,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    result = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detection Result")
        st.image(result, use_container_width=True)

    st.success(f"Number of faces detected: {len(faces)}")

else:
    st.info("Please upload an image to start face detection.")