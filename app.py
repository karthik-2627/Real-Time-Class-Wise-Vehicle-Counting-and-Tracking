import streamlit as st
import cv2
import pandas as pd
import tempfile
import os
from pathlib import Path
from vechile_tracker import process_video

st.set_page_config(page_title="Vehicle Counting & Tracking", page_icon="🚗", layout="wide")

st.title("🚦 Real-Time Class-Wise Vehicle Counting and Tracking")
st.write("Upload a traffic video to detect, track, and count cars, motorcycles, buses, and trucks.")

with st.sidebar:
    st.header("Processing settings")
    confidence = st.slider("Detection confidence", 0.10, 0.90, 0.35, 0.05)
    line_position = st.slider("Counting line position (%)", 10, 90, 55, 5)
    model_name = st.selectbox("YOLO model", ["yolov8n.pt", "yolov8s.pt"], index=0)
    st.caption("The first run downloads the selected YOLO model if it is not already available.")

uploaded = st.file_uploader("Upload a traffic video", type=["mp4", "avi", "mov", "mkv"])

if uploaded:
    st.video(uploaded)
    if st.button("▶️ Start vehicle tracking", type="primary"):
        progress = st.progress(0, text="Preparing video...")
        status = st.empty()

        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, uploaded.name)
            output_path = os.path.join(temp_dir, "tracked_output.mp4")
            csv_path = os.path.join(temp_dir, "vehicle_counts.csv")

            with open(input_path, "wb") as f:
                f.write(uploaded.getbuffer())

            def update_progress(value, message):
                progress.progress(min(value, 100), text=message)
                status.info(message)

            try:
                counts, total, processed_frames = process_video(
                    input_path=input_path,
                    output_path=output_path,
                    csv_path=csv_path,
                    model_name=model_name,
                    confidence=confidence,
                    line_position_percent=line_position,
                    progress_callback=update_progress
                )

                st.success(f"Processing complete! Analysed {processed_frames} frames.")
                st.subheader("Class-wise vehicle count")

                cols = st.columns(5)
                labels = ["Car", "Motorcycle", "Bus", "Truck", "Total"]
                values = [counts.get("car", 0), counts.get("motorcycle", 0),
                          counts.get("bus", 0), counts.get("truck", 0), total]
                for col, label, value in zip(cols, labels, values):
                    col.metric(label, value)

                st.subheader("Vehicle count chart")
                chart_df = pd.DataFrame({
                    "Vehicle class": ["Car", "Motorcycle", "Bus", "Truck"],
                    "Count": [counts.get("car", 0), counts.get("motorcycle", 0),
                              counts.get("bus", 0), counts.get("truck", 0)]
                }).set_index("Vehicle class")
                st.bar_chart(chart_df)

                st.subheader("Processed video")
                st.video(output_path)

                with open(output_path, "rb") as f:
                    st.download_button(
                        "⬇️ Download tracked video",
                        data=f.read(),
                        file_name="vehicle_tracking_output.mp4",
                        mime="video/mp4"
                    )

                report = pd.DataFrame(
                    [{"Vehicle class": k.title(), "Count": v} for k, v in counts.items()]
                    + [{"Vehicle class": "Total", "Count": total}]
                )
                st.download_button(
                    "⬇️ Download CSV report",
                    data=report.to_csv(index=False).encode("utf-8"),
                    file_name="vehicle_count_report.csv",
                    mime="text/csv"
                )
            except Exception as exc:
                st.error(f"Could not process this video: {exc}")
                st.info("Check that the video is valid and that the required packages and model download are available.")
else:
    st.info("Choose an MP4, AVI, MOV, or MKV video to begin.")
