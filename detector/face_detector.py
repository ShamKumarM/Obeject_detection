import cv2

class FaceDetector:
    """
    Lightweight CPU Face Detector using OpenCV Haar Cascades.
    """
    def __init__(self):
        # Load the pre-trained Haar Cascade classifier for frontal faces
        # cv2.data.haarcascades points to the installation path of the classifiers
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
    def detect(self, frame):
        """
        Detects faces in the given frame.
        Optimization: Operates on grayscale image.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # scaleFactor: Parameter specifying how much the image size is reduced at each image scale.
        # minNeighbors: Parameter specifying how many neighbors each candidate rectangle should have to retain it.
        # minSize: Minimum possible object size. Faces smaller than that are ignored.
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        return faces

    def draw_faces(self, frame, faces):
        """Draws bounding boxes around detected faces."""
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, 'Face', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        return frame
