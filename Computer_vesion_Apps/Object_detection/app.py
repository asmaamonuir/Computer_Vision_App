import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
from collections import Counter

# Page configuration
st.set_page_config(
    page_title="Object Detection",
    layout="wide"
)

# Title
st.title("Object Detection App")
st.write("Detect and recognize objects in images using YOLO.")

st.divider()

# Load YOLO model
@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()

# Upload image
uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

# Confidence threshold
confidence = st.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    # Detect objects
    results = model.predict(
        source=image,
        conf=confidence,
        verbose=False
    )

    result = results[0]

    # Draw bounding boxes
    annotated_image = result.plot()

    # Convert BGR to RGB
    annotated_image = annotated_image[:, :, ::-1]

    # Display images
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detection Result")
        st.image(annotated_image, use_container_width=True)

    # Get detected objects
    detected_objects = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = result.names[class_id]
        conf = float(box.conf[0])

        detected_objects.append({
            "Object": class_name,
            "Confidence": f"{conf:.2%}"
        })

    # Display statistics
    st.divider()
    st.subheader("Detection Statistics")

    total_objects = len(detected_objects)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Objects Detected", total_objects)

    with col2:
        unique_objects = len(set(
            obj["Object"] for obj in detected_objects
        ))
        st.metric("Unique Object Classes", unique_objects)

    # Display detected objects
    if total_objects > 0:

        st.subheader("Detected Objects")

        st.dataframe(
            detected_objects,
            use_container_width=True
        )

        counts = Counter(
            obj["Object"] for obj in detected_objects
        )

        st.subheader("Objects Summary")

        for name, count in counts.items():
            st.write(f"**{name}:** {count}")

    else:
        st.warning("No objects detected in this image.")

else:
    st.info("Please upload an image to start object detection.")