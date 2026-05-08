# AI-Based Smart Camera Enhancement System

This project is a real-time, CPU-optimized computer vision pipeline built in Python. It simulates the kind of modular image processing pipeline found in embedded systems (like Qualcomm edge AI chips), offering features such as low-light enhancement, real-time object detection, and face detection—all running efficiently without a GPU.

## Features

- **Live Webcam Processing**: Captures and processes frames from the webcam in real-time.
- **Low-light Enhancement**: Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) and Gamma correction for improved visibility.
- **Noise Reduction**: Uses edge-preserving Bilateral filtering to smooth image noise while retaining detail.
- **Object Detection (CPU Optimized)**: Integrates YOLOv8n (nano) running locally on CPU.
- **Face Detection**: Uses lightweight Haar Cascades for extremely fast CPU face detection.
- **Real-time UI**: Interactive display with keyboard toggles to turn pipeline stages on/off on the fly.
- **FPS Monitoring**: Tracks system performance dynamically.

## Tech Stack

- **Language**: Python 3.x
- **Computer Vision**: OpenCV (`opencv-python`)
- **AI/ML**: Ultralytics (YOLOv8n), OpenCV Haar Cascades
- **Matrix Math**: NumPy

## Architecture & Optimization Strategies

To ensure this pipeline runs smoothly on a CPU, several optimizations have been implemented:

1. **Background Webcam Threading**: Standard `cv2.VideoCapture` operations block the main processing thread. This system uses a dedicated background thread to read frames, completely eliminating I/O wait times.
2. **Inference Resizing**: Large frames (e.g., 720p) are computationally expensive for neural networks. YOLOv8n handles internal resizing to a smaller inference resolution (`320x320`), decoupling UI display quality from AI computation speed.
3. **Lookup Tables (LUT)**: Pixel-wise brightness modifications (Gamma correction) use precomputed NumPy lookup tables, reducing complex exponentiation math to an $O(1)$ memory fetch per pixel.
4. **Lightweight Models**: Selected YOLOv8n and Haar cascades instead of heavier transformers or two-stage detectors to guarantee CPU viability.
5. **Grayscale Processing**: Face detection converts frames to grayscale before inference to drastically reduce matrix dimensions.

## Installation & Setup

1. **Clone or download** this repository.
2. Ensure you have Python installed (3.8+ recommended).
3. Open a terminal in the project directory and install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. *Note: The YOLOv8n model (`yolov8n.pt`) will download automatically the first time you run the script.*

## How to Run

1. Make sure your webcam is connected.
2. Run the main application:
   ```bash
   python app.py
   ```
3. A window will appear showing your webcam feed.
4. Use the following keyboard controls to interact with the pipeline:
   - `e` : Toggle Low-light Image Enhancement
   - `o` : Toggle Object Detection (YOLOv8)
   - `f` : Toggle Face Detection
   - `q` : Quit Application

## Future Improvements
- **Frame Skipping logic**: Implementing a strict scheduler to skip object detection on certain frames if FPS dips below a target threshold, interpolating bounding boxes on the skipped frames.
- **ONNX Export**: Converting the `.pt` YOLO model to ONNX and using `onnxruntime` could yield slightly better pure CPU inference speeds compared to the native PyTorch runtime.
- **DeepSORT Tracking**: Adding object tracking to assign IDs to detected objects across frames.
