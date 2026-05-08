import cv2
import threading

class WebcamStream:
    """
    Dedicated class to read webcam frames in a separate background thread.
    This prevents I/O blocking from slowing down the main processing loop.
    """
    def __init__(self, src=0, width=1280, height=720):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        
        # Read the first frame
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
        self.lock = threading.Lock()
        
    def start(self):
        """Start the thread to read frames from the video stream."""
        threading.Thread(target=self.update, args=(), daemon=True).start()
        return self
        
    def update(self):
        """Keep looping infinitely until the thread is stopped."""
        while not self.stopped:
            # Grab the next frame
            grabbed, frame = self.stream.read()
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame
                
    def read(self):
        """Return the most recently read frame."""
        with self.lock:
            return self.frame.copy() if self.grabbed and self.frame is not None else None
            
    def stop(self):
        """Stop the thread and release the camera."""
        self.stopped = True
        self.stream.release()
