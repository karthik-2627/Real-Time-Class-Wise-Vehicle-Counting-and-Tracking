# Real-Time Class-Wise Vehicle Counting and Tracking

**Author: Tirunam Karthik**

## 1. Project Overview

The Real-Time Class-Wise Vehicle Counting and Tracking project is a computer vision application designed to identify, track and count different types of vehicles from uploaded traffic videos. The main aim of this project is to automate the vehicle monitoring process and reduce the need for manual counting.

The system uses a pretrained YOLOv8 model to detect vehicles and ByteTrack to track their movements across consecutive video frames. It identifies four major vehicle categories: cars, motorcycles, buses and trucks.

The application allows users to upload traffic videos and process them through a Streamlit interface. During processing, the system displays bounding boxes, tracking IDs and vehicle center points. A horizontal red line is used as a reference for counting vehicles when they cross it. Finally, the application generates class-wise vehicle counts and provides the processed video and CSV report for download.

## 2. Project Objectives

The primary objective is to develop an automated vehicle monitoring system that can accurately detect, track and count vehicles from traffic footage.

The major objectives include:

- Detect different vehicle categories, including cars, motorcycles, buses and trucks.
- Track each detected vehicle across multiple frames using unique tracking IDs.
- Display bounding boxes around vehicles to make detection results easy to understand.
- Mark the center point of each detected vehicle for line-crossing calculations.
- Implement a horizontal red counting line to identify vehicle movements.
- Count each tracked vehicle only once when it crosses the counting line.
- Generate separate counts for each supported vehicle category.
- Export processed videos and vehicle-counting reports in downloadable formats.
- Provide a simple and user-friendly interface for uploading and processing videos.

## 3. Technologies and Tools Used

The project uses a combination of computer vision, deep learning and web application technologies.

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLOv8 | Vehicle detection |
| ByteTrack | Object tracking and ID assignment |
| OpenCV | Video processing and annotation |
| Streamlit | Interactive web application |
| NumPy | Numerical operations |
| Pandas | Vehicle-counting reports and data handling |

### Why these technologies?

- **Python:** Provides a flexible environment for developing computer vision applications.
- **YOLOv8:** Detects multiple vehicles in video frames efficiently.
- **ByteTrack:** Helps maintain vehicle identities across consecutive frames.
- **OpenCV:** Handles video reading, frame processing and visual annotations.
- **Streamlit:** Makes it easy for users to interact with the application without requiring a separate frontend.
- **Pandas:** Organizes vehicle-counting information into structured reports.

## 4. Project Architecture

The project follows a simple processing pipeline, starting with video input and ending with downloadable results.

**Workflow:**

1. Video Upload
2. Frame Extraction
3. Vehicle Detection using YOLOv8
4. Vehicle Tracking using ByteTrack
5. Bounding Box and Center Point Annotation
6. Counting Line Crossing Detection
7. Class-Wise Vehicle Counting
8. Output Video and CSV Report Generation

Each stage contributes to the overall vehicle-monitoring process and helps convert raw traffic footage into meaningful information.

## 5. Project Folder Structure

The project is organized into separate files and folders to make the code easier to understand, maintain and update.

```text
vehicle_counting_tracking/
│
├── app.py
├── vehicle_tracker.py
├── requirements.txt
├── README.md
│
├── models/
│   └── yolov8n.pt
│
├── uploads/
│   └── traffic.mp4
│
└── outputs/
    ├── tracked_video.mp4
    └── vehicle_counts.csv
```

**File descriptions:**

- `app.py`: Handles the Streamlit interface, video upload and user interaction.
- `vehicle_tracker.py`: Contains the main vehicle detection, tracking and counting logic.
- `requirements.txt`: Lists the Python libraries required to run the project.
- `models/`: Stores the pretrained YOLOv8 model weights.
- `uploads/`: Stores input traffic videos.
- `outputs/`: Stores processed videos and generated reports.

## 6. Installation and Setup

To run the project locally, Python 3.10 or Python 3.11 is recommended.

**Step 1: Clone or download the project**

Open the project folder in Visual Studio Code.

**Step 2: Create a virtual environment**

```bash
python -m venv venv
```

**Step 3: Activate the environment**

For Windows:

```bash
venv\Scripts\activate
```

For macOS/Linux:

```bash
source venv/bin/activate
```

**Step 4: Install the required dependencies**

```bash
pip install -r requirements.txt
```

**Step 5: Download the YOLOv8 model**

The application uses the pretrained `yolov8n.pt` model by default. The model can be downloaded automatically by Ultralytics during the first run if it is not already available locally. An internet connection is required for this initial download.

## 7. Running the Application

After completing the installation, execute the following command in the terminal:

```bash
streamlit run app.py
```

Once the application starts, Streamlit provides a local URL that can be opened in a web browser.

The user can then:

1. Open the application.
2. Upload a traffic video in MP4, AVI, MOV or MKV format.
3. Adjust the available detection and counting settings.
4. Click the **Start Vehicle Tracking** button.
5. View the processed video with vehicle detections and tracking IDs.
6. Check the total number of vehicles detected in each category.
7. Download the processed video and CSV report.

## 8. Working Methodology

The system processes the uploaded traffic video frame by frame.

**Step 1: Video Processing**

OpenCV reads the uploaded video and extracts individual frames for analysis.

**Step 2: Vehicle Detection**

The YOLOv8 model analyzes each frame and identifies vehicles belonging to the supported categories. It generates bounding boxes and confidence scores for detected objects.

**Step 3: Vehicle Tracking**

ByteTrack associates detected vehicles across consecutive frames and assigns tracking IDs. This helps the system recognize the same vehicle as it moves through the video.

**Step 4: Visual Annotation**

OpenCV draws bounding boxes around detected vehicles and displays their tracking IDs. A small circle marks the center point of each vehicle.

**Step 5: Line-Crossing Detection**

A horizontal red line is drawn across the video frame. The system monitors vehicle center positions and checks whether a tracked vehicle crosses this line.

**Step 6: Vehicle Counting**

When a tracked vehicle crosses the counting line, the system increases the corresponding vehicle category count. A set of already-counted tracking IDs helps prevent the same track from being counted repeatedly.

**Step 7: Result Generation**

After video processing is completed, the application displays the class-wise vehicle totals and generates an annotated output video along with a CSV report.

## 9. Supported Vehicle Categories

The project uses the COCO pretrained YOLOv8 model, which supports the following vehicle categories:

| Vehicle Category | COCO Class ID |
|---|---:|
| Car | 2 |
| Motorcycle | 3 |
| Bus | 5 |
| Truck | 7 |

The system filters detections using these class IDs so that only the selected vehicle categories are included in the counting process.

## 10. Key Features of the Project

- **Automated Vehicle Detection:** Identifies vehicles directly from uploaded traffic videos.
- **Class-Wise Identification:** Separates cars, motorcycles, buses and trucks.
- **Unique Tracking IDs:** Assigns IDs to detected vehicles to follow their movements.
- **Visual Tracking:** Displays bounding boxes, vehicle IDs and center points.
- **Line-Based Counting:** Counts vehicles when their center points cross a horizontal reference line.
- **Interactive Dashboard:** Provides a simple interface for uploading and processing videos.
- **Downloadable Results:** Allows users to save annotated videos and CSV reports.
- **Automated Processing:** Reduces the need for manual vehicle counting.

## 11. Challenges Faced During Development

While developing the project, several technical challenges needed attention.

**1. Vehicle Detection Accuracy**

Detecting vehicles in crowded traffic conditions can be challenging because vehicles may overlap or appear partially hidden. The pretrained YOLOv8 model helps identify vehicles, but detection quality depends on video conditions.

**2. Maintaining Tracking IDs**

When vehicles move behind other vehicles or disappear temporarily, the tracker may lose their identities. ByteTrack helps maintain tracking consistency, although ID changes can still occur.

**3. Duplicate Vehicle Counting**

A vehicle may remain visible across multiple frames after crossing the counting line. To avoid repeated counting, the implementation uses tracking IDs to ensure each track is counted only once.

**4. Video Processing Performance**

Processing high-resolution videos requires additional computing resources. The processing speed depends on the system configuration, video quality and availability of GPU acceleration.

**5. Video Input and Output Handling**

Handling different video formats and ensuring that the processed video is saved correctly required proper integration of OpenCV and Streamlit.

## 12. Limitations

Although the application automates vehicle counting, certain limitations should be considered:

- Detection accuracy may decrease in poor lighting, heavy traffic and low-resolution videos.
- Long-term occlusion can cause tracking ID changes.
- The current implementation counts vehicles crossing the line in both directions.
- Vehicles already beyond the counting line in the first frame are not counted.
- The pretrained model is not specifically trained for every traffic-camera environment.
- The processing speed depends on available hardware and video resolution.
- Counting accuracy may be affected by camera position and vehicle movement.

## 13. Future Enhancements

The project can be extended with additional features to improve its usefulness in real-world traffic monitoring.

- **Entry and Exit Counting:** Separate vehicles moving in opposite directions.
- **Vehicle Speed Estimation:** Estimate vehicle speed using frame movement and camera calibration.
- **Multi-Lane Monitoring:** Track and count vehicles across multiple lanes.
- **Custom Model Training:** Train a model using traffic-specific datasets for improved detection.
- **Traffic Density Analysis:** Analyze vehicle density during different time intervals.
- **Real-Time Camera Integration:** Connect the system to live CCTV or traffic camera feeds.
- **Database Integration:** Store vehicle-counting results for historical analysis.
- **Advanced Dashboard:** Display graphical reports, traffic trends and category-wise statistics.

## 14. Real-World Applications

This project can be useful in several areas where traffic monitoring and vehicle analysis are important.

- Smart city traffic management systems.
- Highway and road traffic monitoring.
- Vehicle density analysis at busy intersections.
- Traffic pattern analysis for urban planning.
- Transportation research and data collection.
- Automated vehicle monitoring at entry and exit points.

## 15. Conclusion

The Real-Time Class-Wise Vehicle Counting and Tracking project demonstrates how computer vision and deep learning can be used to automate vehicle monitoring from traffic videos.

By combining YOLOv8 for vehicle detection, ByteTrack for object tracking and OpenCV for video processing, the system identifies different vehicle categories and counts them based on their movement across a predefined counting line.

The Streamlit interface makes the application easy to use, while the generated video and CSV report provide useful outputs for further analysis. Overall, this project provided practical experience in object detection, multi-object tracking, video processing and application development. It also creates a foundation for developing more advanced intelligent traffic-monitoring systems.

## 16. Author

**Tirunam Karthik**

Aspiring AI & ML Engineer | Python | Machine Learning | Deep Learning | Computer Vision

This project was developed as part of my practical learning in Artificial Intelligence, Machine Learning and Computer Vision, with a focus on applying deep learning techniques to real-world traffic-monitoring problems.

**Skills Demonstrated:**
- Python Programming
- Computer Vision
- Object Detection
- YOLOv8
- ByteTrack
- OpenCV
- Streamlit
- Data Processing and Visualization

---

**Project Title:** Real-Time Class-Wise Vehicle Counting and Tracking

**Developed by:** Tirunam Karthik
