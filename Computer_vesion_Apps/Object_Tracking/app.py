import streamlit as st
import cv2
import tempfile
import os
from ultralytics import YOLO
from collections import Counter

st.set_page_config(
    page_title="Object Tracking",
    layout="wide"
)

st.title("Object Tracking App")
st.write("Track moving objects in videos using YOLO and ByteTrack.")

st.divider()

@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")

model = load_model()

uploaded_file = st.file_uploader(
    "Upload a Video",
    type=["mp4", "avi", "mov", "mkv"]
)

confidence = st.slider(
    "Confidence Threshold",
    0.1, 1.0, 0.5, 0.05
)

if uploaded_file is not None:

    # Save uploaded video
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp4"
    ) as temp_input:
        temp_input.write(uploaded_file.read())
        input_path = temp_input.name

    cap = cv2.VideoCapture(input_path)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        fps = 25

    st.subheader("Original Video")
    st.video(uploaded_file)

    if st.button("Start Tracking"):

        output_path = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ).name

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        out = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        progress = st.progress(0)
        status = st.empty()

        tracked_ids = set()
        object_counts = Counter()

        frame_count = 0

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                verbose=False
            )

            result = results[0]

            if result.boxes is not None:

                boxes = result.boxes

                if boxes.id is not None:

                    ids = boxes.id.int().cpu().tolist()
                    classes = boxes.cls.int().cpu().tolist()

                    for track_id, class_id in zip(ids, classes):

                        tracked_ids.add(track_id)

                        class_name = result.names[class_id]
                        object_counts[class_name] += 1

            # Draw tracking results
            annotated_frame = result.plot()

            out.write(annotated_frame)

            frame_count += 1

            if total_frames > 0:
                progress.progress(
                    min(frame_count / total_frames, 1.0)
                )

            status.write(
                f"Processing frame: {frame_count}/{total_frames}"
            )

        cap.release()
        out.release()

        progress.progress(1.0)
        status.success("Tracking completed successfully!")

        st.divider()

        st.subheader("Tracking Result")

        st.video(output_path)

        st.subheader("Tracking Statistics")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Total Unique Tracked IDs",
                len(tracked_ids)
            )

        with col2:
            st.metric(
                "Processed Frames",
                frame_count
            )

        st.subheader("Tracked Objects")

        if tracked_ids:

            for name, count in object_counts.items():
                st.write(f"**{name}:** {count} detections")

        else:
            st.warning("No objects were tracked.")

        with open(output_path, "rb") as video_file:
            st.download_button(
                "Download Tracked Video",
                data=video_file,
                file_name="tracked_video.mp4",
                mime="video/mp4"
            )

        os.remove(input_path)
        os.remove(output_path)

    else:
        cap.release()

else:
    st.info("Please upload a video to start tracking.")