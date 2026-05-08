import time
from collections import deque

class FPSCounter:
    def __init__(self, buffer_size=30):
        self.buffer_size = buffer_size
        self.times = deque(maxlen=buffer_size)
        self.last_time = time.time()
        
    def update(self):
        """Update the FPS counter."""
        current_time = time.time()
        self.times.append(current_time - self.last_time)
        self.last_time = current_time
        
    def get_fps(self):
        """Calculate the average FPS over the buffer."""
        if len(self.times) == 0:
            return 0.0
        avg_time = sum(self.times) / len(self.times)
        return 1.0 / avg_time if avg_time > 0 else 0.0
