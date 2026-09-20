"""
Core implementation of the M-Transform.

The M-Transform maps an image into a representation that is (approximately)
invariant to rotation and scale by:
1. Converting to grayscale and centering
2. Applying a log-polar transform
3. Computing a 2D FFT (angular + radial)
4. Taking the magnitude spectrum and normalizing
"""

import numpy as np
import cv2
from skimage import color, transform

EPS = 1e-9


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert RGB image to grayscale float32."""
    if img.ndim == 3:
        return color.rgb2gray(img).astype(np.float32)
    return img.astype(np.float32)


def center_crop_square(img: np.ndarray) -> np.ndarray:
    """Center-crop the image to a square."""
    h, w = img.shape[:2]
    size = min(h, w)
    start_x = (w - size) // 2
    start_y = (h - size) // 2
    return img[start_y:start_y + size, start_x:start_x + size]


def resize_image(img: np.ndarray, size: int = 256) -> np.ndarray:
    """Resize image with anti-aliasing."""
    return transform.resize(img, (size, size), anti_aliasing=True)


def log_polar(img: np.ndarray) -> np.ndarray:
    """Apply log-polar transformation."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    max_r = np.hypot(center[0], center[1])
    M = h / np.log(max_r + EPS)
    img8 = (img * 255).astype(np.uint8)
    lp = cv2.logPolar(img8, center, M, cv2.INTER_LINEAR)
    return lp.astype(np.float32) / 255.0


def m_transform(img: np.ndarray, output_size=(64, 128)) -> np.ndarray:
    """
    Compute the M-Transform of an image.

    Returns a normalized float32 array of shape `output_size`.
    """
    img = to_gray(img)
    img = center_crop_square(img)
    img = resize_image(img, 256)

    lp = log_polar(img)
    lp = transform.resize(lp, output_size, anti_aliasing=True)

    # FFT along angular axis (rotation → phase shift)
    F_theta = np.fft.fft(lp, axis=1)
    # FFT along radial axis (scale → phase shift)
    F_scale = np.fft.fft(F_theta, axis=0)

    spectrum = np.abs(np.fft.fftshift(F_scale))
    spectrum = np.log(spectrum + EPS)
    spectrum = (spectrum - spectrum.min()) / (spectrum.max() - spectrum.min() + EPS)

    return spectrum.astype(np.float32)