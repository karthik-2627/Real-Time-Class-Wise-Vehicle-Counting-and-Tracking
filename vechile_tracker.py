import cv2
import pandas as pd
from collections import defaultdict
from ultralytics import YOLO

# COCO class IDs used by the pretrained YOLO model.
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
DISPLAY_COLORS = {
    "car": (0, 220, 0),
    "motorcycle": (255, 180, 0),
    "bus": (0, 180, 255),
    "truck": (255, 0, 180),
}

def crossed_line(previous, current, line_y):
    """Return True when a track's center moves from one side of the line to the other."""
    if previous is None or current is None:
        return False
    return ((previous[1] < line_y <= current[1]) or
            (previous[1] >= line_y > current[1]))

def process_video(input_path, output_path, csv_path, model_name="yolov8n.pt",
                  confidence=0.35, line_position_percent=55, progress_callback=None):
    model = YOLO(model_name)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("The uploaded file could not be opened as a video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("The video has invalid frame dimensions.")

    line_y = int(height * line_position_percent / 100)
    # mp4v is widely supported by OpenCV; Streamlit can play the resulting MP4.
    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the output video.")

    last_centers = {}
    counted_ids = set()
    counts = defaultdict(int)
    frame_number = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_number += 1

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=confidence,
                classes=list(VEHICLE_CLASSES.keys()),
                verbose=False
            )

            # Counting line is drawn on every frame.
            cv2.line(frame, (0, line_y), (width, line_y), (0, 0, 255), 3)
            cv2.putText(frame, "COUNTING LINE", (15, max(30, line_y - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            boxes = results[0].boxes if results and len(results) else None
            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy().astype(int)
                class_ids = boxes.cls.cpu().numpy().astype(int)
                track_ids = boxes.id.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy()

                for box, class_id, track_id, score in zip(
                    xyxy, class_ids, track_ids, confidences
                ):
                    if class_id not in VEHICLE_CLASSES:
                        continue

                    vehicle = VEHICLE_CLASSES[class_id]
                    x1, y1, x2, y2 = box.tolist()
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    color = DISPLAY_COLORS[vehicle]

                    # Draw bounding box, tracking ID, and center circle.
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(frame, center, 5, (255, 255, 255), -1)
                    cv2.circle(frame, center, 7, (0, 0, 0), 2)
                    label = f"{vehicle} ID:{track_id} {score:.2f}"
                    cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                    previous = last_centers.get(track_id)
                    if track_id not in counted_ids and crossed_line(previous, center, line_y):
                        counts[vehicle] += 1
                        counted_ids.add(track_id)
                    last_centers[track_id] = center

            # Live class-wise count overlay.
            panel_y = 30
            for vehicle in ["car", "motorcycle", "bus", "truck"]:
                text = f"{vehicle.title()}: {counts[vehicle]}"
                cv2.putText(frame, text, (15, panel_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            DISPLAY_COLORS[vehicle], 2)
                panel_y += 28

            writer.write(frame)

            if progress_callback and total_frames > 0 and frame_number % 5 == 0:
                percent = int(frame_number * 100 / total_frames)
                progress_callback(percent, f"Processing frame {frame_number}/{total_frames}...")

    finally:
        cap.release()
        writer.release()

    ordered_counts = {
        "car": int(counts["car"]),
        "motorcycle": int(counts["motorcycle"]),
        "bus": int(counts["bus"]),
        "truck": int(counts["truck"]),
    }
    total = sum(ordered_counts.values())
    pd.DataFrame(
        [{"Vehicle class": key.title(), "Count": value}
         for key, value in ordered_counts.items()]
    ).to_csv(csv_path, index=False)

    if progress_callback:
        progress_callback(100, "Finished processing.")
    return ordered_counts, total, frame_number
