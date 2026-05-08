"""
Configuration settings for the Smart Camera System.
"""

# Video Input
CAMERA_INDEX = 0

# UI Settings
UI_WIDTH = 1280
UI_HEIGHT = 720
TARGET_FPS = 30

# Inference Settings
# Lower resolution for faster YOLO CPU inference
INFERENCE_WIDTH = 320  
INFERENCE_HEIGHT = 320

# Initial Pipeline States
ENABLE_ENHANCEMENT = False
ENABLE_OBJECT_DETECTION = True
ENABLE_FACE_DETECTION = False

# YOLO Model path
YOLO_MODEL_PATH = "yolov8n.pt"  # Will automatically download if not present
