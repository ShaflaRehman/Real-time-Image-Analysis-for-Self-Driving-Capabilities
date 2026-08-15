# Real-time-Image-Analysis-for-Self-Driving-Capabilities
## Overview

This project is a real-time computer vision system designed to assist autonomous vehicle navigation through lane detection, steering guidance, and obstacle detection. Using OpenCV and image processing techniques, the system analyzes video frames to identify road lanes, estimate driving direction, and detect potential obstacles within the driving path.

The application processes video streams frame-by-frame and provides visual feedback for lane positioning, steering decisions, and emergency braking alerts.

## Features

### Lane Detection

* Detects road lane markings using Canny Edge Detection
* Applies Region of Interest (ROI) masking to focus on road areas
* Uses Hough Line Transform for lane line extraction
* Supports both left and right lane detection

### Steering Guidance

* Calculates lane center position
* Determines vehicle deviation from lane center
* Provides steering recommendations:

  * Straight
  * Left
  * Right

### Lane Direction Classification

* Forward
* Left Turn
* Right Turn
* No Lanes Detected

### Obstacle Detection

* Detects objects within the road area
* Uses connected component analysis
* Highlights detected obstacles
* Generates brake warnings when obstacles are present

### Real-Time Video Processing

* Processes video files
* Supports live camera input
* Frame skipping optimization for improved performance
* Real-time visualization of results

## Technologies Used

* Python
* OpenCV (cv2)
* NumPy
* Computer Vision
* Image Processing

## Processing Pipeline

1. Capture Video Frame
2. Convert and Filter Colors
3. Apply Gaussian Blur
4. Perform Edge Detection (Canny)
5. Extract Region of Interest (ROI)
6. Detect Lane Lines using Hough Transform
7. Calculate Steering Direction
8. Detect Obstacles
9. Display Results and Alerts

The main processing pipeline is implemented inside the `process_frame()` function.

## Key Algorithms

### Lane Detection

* Gaussian Blur
* Canny Edge Detection
* Region of Interest Masking
* Probabilistic Hough Transform

### Direction Estimation

* Slope Analysis
* Lane Center Calculation
* Deviation-Based Steering Decisions

### Object Detection

* Color Segmentation
* Connected Components Analysis
* Contour Detection

## Output Information

The system overlays the following information on processed frames:

* Lane Direction
* Steering Direction
* Obstacle Detection Status
* Brake Warning Alerts

When an obstacle is detected, the system displays:

```text
OBJECT DETECTED: YES
APPLY BRAKE
```

Otherwise:

```text
OBJECT DETECTED: NO
```

## Project Structure

```text
main.py
│
├── Lane Detection
├── Steering Decision Module
├── Road Area Extraction
├── Obstacle Detection Module
├── Video Processing
└── Camera Processing
```

## Running the Project

### Install Dependencies

```bash
pip install opencv-python numpy
```

### Run Video Processing

```bash
python main.py
```

The application processes the configured video file and displays real-time lane detection results.

## Future Improvements

* Deep Learning based lane detection
* YOLO-based object detection
* Traffic sign recognition
* Vehicle tracking
* Autonomous steering control
* Real-time Raspberry Pi deployment
* GPS integration

## Applications

* Autonomous Vehicles
* Advanced Driver Assistance Systems (ADAS)
* Smart Transportation Systems
* Robotics Navigation
* Road Safety Monitoring

## Author

**Shafla Rehman**

Computer Engineering, NUST

## License

This project is intended for educational and research purposes.
