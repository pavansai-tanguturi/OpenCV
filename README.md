# OpenCV Handwriting & Game Project

This project demonstrates the use of OpenCV and Mediapipe for interactive hand-tracking applications, including:

- **Handwriting Tracing Game (`handdraw.py`)**: Trace letters in the air using your hand, with real-time accuracy feedback.
- **SCOOP'D Game (`scoopd.py`)**: Catch falling letters with a virtual bucket controlled by your hand.

## Features
- Real-time hand tracking using Mediapipe
- Interactive OpenCV-based games
- Machine learning backend with Flask

## Setup Instructions

1. **Clone the repository and navigate to the project folder.**
2. **Create a virtual environment (recommended):**
   ```
   python3 -m venv venv
   source venv/bin/activate
   ```
3. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```
4. **Run the games:**
   ```
   python handdraw.py
   python scoopd.py
   ```

## Requirements
- Python 3.7+
- Webcam (for hand tracking)
- OpenCV, Mediapipe, Flask, scikit-learn, pandas, numpy

## Notes
- For `scoopd.py`, ensure `src/bucket.png` exists for the bucket overlay.
- All code is cross-platform (Windows, macOS, Linux) but tested on macOS.

## About OpenCV
[OpenCV](https://opencv.org/) (Open Source Computer Vision Library) is an open-source computer vision and machine learning software library. It provides a common infrastructure for computer vision applications and accelerates the use of machine perception in commercial products. In this project, OpenCV is used for:
- Capturing webcam video
- Drawing UI elements and overlays
- Real-time visualization of hand tracking

## License
This project is for educational and demonstration purposes.
