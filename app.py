import cv2
import sys
import time
from utils.config import *
from utils.fps_counter import FPSCounter
from utils.webcam_stream import WebcamStream
from enhancement.image_enhancer import ImageEnhancer
from detector.face_detector import FaceDetector
from detector.object_detector import ObjectDetector

def main():
    print("[INFO] Starting Smart Camera System...")
    
    # Initialize background webcam stream
    print("[INFO] Starting webcam thread...")
    stream = WebcamStream(src=CAMERA_INDEX, width=UI_WIDTH, height=UI_HEIGHT).start()
    time.sleep(1.0) # Allow camera sensor to warm up
    
    # Initialize modules
    enhancer = ImageEnhancer()
    face_detector = FaceDetector()
    object_detector = ObjectDetector(model_path=YOLO_MODEL_PATH, inference_size=(INFERENCE_WIDTH, INFERENCE_HEIGHT))
    fps_counter = FPSCounter()
    
    # State flags
    enable_enhancement = ENABLE_ENHANCEMENT
    enable_object_detection = ENABLE_OBJECT_DETECTION
    enable_face_detection = ENABLE_FACE_DETECTION
    
    print("\n" + "="*50)
    print("Camera Pipeline Active!")
    print("Controls:")
    print("  'e' - Toggle Image Enhancement (CLAHE/Gamma/Denoise)")
    print("  'o' - Toggle Object Detection (YOLOv8n CPU)")
    print("  'f' - Toggle Face Detection (Haar Cascades)")
    print("  'q' - Quit Application")
    print("="*50 + "\n")

    try:
        while True:
            frame = stream.read()
            if frame is None:
                continue
                
            display_frame = frame.copy()
            
            # --- 1. Enhancement Stage ---
            if enable_enhancement:
                display_frame = enhancer.enhance(display_frame)
                
            # --- 2. Face Detection Stage ---
            if enable_face_detection:
                faces = face_detector.detect(display_frame)
                display_frame = face_detector.draw_faces(display_frame, faces)
                
            # --- 3. Object Detection Stage ---
            object_count = 0
            if enable_object_detection:
                detections = object_detector.detect(display_frame)
                display_frame = object_detector.draw_detections(display_frame, detections)
                object_count = len(detections)
                
            # --- Update FPS ---
            fps_counter.update()
            fps = fps_counter.get_fps()
            
            # --- UI Overlays ---
            # Status panel background
            cv2.rectangle(display_frame, (10, 10), (300, 130), (0, 0, 0), -1)
            
            # Draw FPS
            fps_color = (0, 255, 0) if fps > 15 else (0, 165, 255)
            cv2.putText(display_frame, f"FPS: {fps:.1f}", (20, 35), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
                        
            # Draw pipeline status
            enh_color = (0, 255, 0) if enable_enhancement else (150, 150, 150)
            cv2.putText(display_frame, f"Enhancement [E]: {'ON' if enable_enhancement else 'OFF'}", (20, 65), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, enh_color, 1)
                        
            obj_color = (0, 255, 0) if enable_object_detection else (150, 150, 150)
            cv2.putText(display_frame, f"Object Det  [O]: {'ON' if enable_object_detection else 'OFF'} ({object_count})", (20, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, obj_color, 1)
                        
            face_color = (0, 255, 0) if enable_face_detection else (150, 150, 150)
            cv2.putText(display_frame, f"Face Det    [F]: {'ON' if enable_face_detection else 'OFF'}", (20, 115), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, face_color, 1)
            
            # Show the frame
            cv2.imshow("Smart Camera Pipeline (Qualcomm Edge AI Sim)", display_frame)
            
            # Handle key events
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('e'):
                enable_enhancement = not enable_enhancement
            elif key == ord('o'):
                enable_object_detection = not enable_object_detection
            elif key == ord('f'):
                enable_face_detection = not enable_face_detection
                
    except KeyboardInterrupt:
        print("[INFO] Program interrupted by user.")
    except Exception as e:
        print(f"[ERROR] An error occurred: {e}")
    finally:
        print("[INFO] Cleaning up resources...")
        stream.stop()
        cv2.destroyAllWindows()
        print("[INFO] System exited gracefully.")

if __name__ == "__main__":
    main()
