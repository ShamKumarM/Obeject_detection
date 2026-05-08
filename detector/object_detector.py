import cv2
from ultralytics import YOLO

class ObjectDetector:
    """
    Lightweight CPU Object Detector using YOLOv8n via Ultralytics.
    """
    def __init__(self, model_path="yolov8n.pt", inference_size=(320, 320)):
        # Load YOLO model and force it to run on CPU
        print(f"[INFO] Loading YOLO model from {model_path} on CPU...")
        self.model = YOLO(model_path)
        self.model.to('cpu')
        
        self.inference_size = inference_size
        
        # Colors for different classes (randomly generated for visual distinction)
        import numpy as np
        np.random.seed(42)
        self.colors = np.random.uniform(0, 255, size=(80, 3))

    def detect(self, frame):
        """
        Runs object detection on the frame.
        Optimization: The frame is resized to inference_size (e.g., 320x320) internally by YOLO,
        but we can also explicitly manage it if needed. Ultralytics handles resizing
        and scaling bounding boxes back to original size automatically.
        """
        # verbose=False reduces console spam for real-time applications
        # imgsz limits the maximum inference size for speed
        results = self.model(frame, imgsz=self.inference_size[0], verbose=False, device='cpu')[0]
        
        detections = []
        # Parse results
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = results.names[cls_id]
            
            # Filter low confidence detections
            if conf > 0.4:
                detections.append({
                    "box": (x1, y1, x2, y2),
                    "confidence": conf,
                    "class_id": cls_id,
                    "class_name": cls_name
                })
                
        return detections

    def draw_detections(self, frame, detections):
        """Draws bounding boxes and labels on the frame."""
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            conf = det["confidence"]
            cls_id = det["class_id"]
            name = det["class_name"]
            
            color = self.colors[cls_id % len(self.colors)]
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label background
            label = f"{name}: {conf:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
            
            # Draw text
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
        return frame
