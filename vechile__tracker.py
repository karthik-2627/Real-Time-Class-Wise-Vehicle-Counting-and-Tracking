import cv2
from ultralytics import YOLO
from collections import defaultdict
import os

MODEL_PATH = "models/yolov8n.pt"

def process_video(video_path, output_path):

    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Cannot open uploaded video")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    counts = defaultdict(set)

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        results = model.track(
            frame,
            persist=True,
            verbose=False
        )

        for result in results:

            if result.boxes.id is None:
                continue

            boxes = result.boxes

            for box, track_id, cls in zip(
                boxes.xyxy.cpu().numpy(),
                boxes.id.int().cpu().tolist(),
                boxes.cls.int().cpu().tolist()
            ):

                vehicle = model.names[cls]

                if vehicle in ["car", "motorcycle", "bus", "truck"]:
                    counts[vehicle].add(track_id)

                    x1, y1, x2, y2 = map(int, box)

                    cv2.rectangle(
                        frame, (x1, y1), (x2, y2),
                        (0, 255, 0), 2
                    )

                    cv2.putText(
                        frame,
                        f"{vehicle} ID:{track_id}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

        writer.write(frame)

    cap.release()
    writer.release()

    return {vehicle: len(ids) for vehicle, ids in counts.items()}