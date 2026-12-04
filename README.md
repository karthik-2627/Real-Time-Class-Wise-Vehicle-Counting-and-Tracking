# Real-Time Class-Wise Vehicle Counting and Tracking

## 1. Project overview
This computer vision project accepts an uploaded traffic video and detects, tracks, and counts vehicles by class. It uses a pretrained YOLO model for object detection and ByteTrack for assigning persistent tracking IDs.

## 2. Objectives
- Detect cars, motorcycles, buses, and trucks in uploaded videos.
- Track detected vehicles with unique IDs across video frames.
- Draw bounding boxes and a circle at each detected vehicle's center.
- Draw a horizontal red counting line.
- Count a tracked vehicle once when its center crosses the counting line.
- Display class-wise totals and export an annotated video and CSV report.

## 3. Technologies
Python, YOLO (Ultralytics), ByteTrack, OpenCV, Streamlit, NumPy, and Pandas.

## 4. Project structure
```text
vehicle_counting_tracking/
├── app.py
├── vehicle_tracker.py
├── requirements.txt
├── README.md
└── outputs/
```

## 5. Installation
Use Python 3.10 or 3.11 for a straightforward setup.

```bash
python -m venv venv
```

Activate the environment:

Windows:
```bash
venv\\Scripts\\activate
```

macOS/Linux:
```bash
source venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## 6. Run the application
From the project folder:
```bash
streamlit run app.py
```
Open the local URL shown in the terminal, upload an MP4/AVI/MOV/MKV traffic video, adjust the settings if needed, and click **Start vehicle tracking**.

The first run downloads the selected YOLO weights (`yolov8n.pt` by default). An internet connection is needed for this initial download.

## 7. How it works
1. OpenCV reads the uploaded video frame by frame.
2. YOLO detects the supported vehicle classes.
3. ByteTrack associates detections between frames and provides tracking IDs.
4. OpenCV draws each bounding box, ID, and center point.
5. A red horizontal line is drawn at the selected percentage of frame height.
6. A track is counted once when its center crosses the line.
7. The app displays class-wise counts and provides video and CSV downloads.

## 8. Supported classes
The pretrained COCO model uses these class IDs:
- Car: 2
- Motorcycle: 3
- Bus: 5
- Truck: 7

## 9. Important notes and limitations
- The default counting logic counts a vehicle when its tracked center crosses the line. Vehicles already beyond the line in the first frame are not counted.
- Tracking quality depends on video resolution, camera angle, lighting, occlusion, and vehicle density.
- A track ID can occasionally change if an object is hidden for a long time or tracking fails. This may affect counts.
- The current implementation counts crossings in either direction. For one-way traffic, add a direction filter.
- The default model is a general pretrained model; it is not specifically fine-tuned for every traffic-camera environment.
- Processing speed depends on hardware. A GPU can improve performance.

## 10. Future enhancements
- Separate entry and exit counts.
- Custom-trained vehicle classes.
- Multiple counting lines and lanes.
- Vehicle speed estimation.
- Congestion analysis and time-based reports.
- Save processed videos and reports in a database.
