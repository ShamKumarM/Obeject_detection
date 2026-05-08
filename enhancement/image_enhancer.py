import cv2
import numpy as np

class ImageEnhancer:
    """
    Handles image enhancement operations like CLAHE, Gamma Correction, and Denoising.
    Optimized for CPU execution.
    """
    def __init__(self):
        # Initialize CLAHE object
        # clipLimit controls contrast limit. tileGridSize divides image into grid for local contrast.
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
        # Precompute Gamma LUT (Look-Up Table) for fast O(1) pixel transformation
        self.gamma_lut = self._build_gamma_lut(gamma=1.2)
        
    def _build_gamma_lut(self, gamma):
        """Builds a lookup table mapping pixel values [0, 255] to their adjusted gamma values."""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return table

    def enhance(self, frame):
        """
        Applies a complete enhancement pipeline:
        1. Denoising (Fast bilateral filter to preserve edges)
        2. Gamma Correction (Brightness adjustment)
        3. CLAHE (Local contrast enhancement in LAB space)
        """
        # 1. Denoising
        # d=5 is diameter of pixel neighborhood. SigmaColor and SigmaSpace control filter strength.
        # Kept low for speed.
        denoised = cv2.bilateralFilter(frame, d=5, sigmaColor=25, sigmaSpace=25)
        
        # 2. Gamma Correction
        gamma_corrected = cv2.LUT(denoised, self.gamma_lut)
        
        # 3. CLAHE
        # Convert to LAB color space to apply CLAHE only to the Lightness channel
        lab = cv2.cvtColor(gamma_corrected, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L-channel
        cl = self.clahe.apply(l)
        
        # Merge channels and convert back to BGR
        limg = cv2.merge((cl, a, b))
        final_enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
        return final_enhanced
