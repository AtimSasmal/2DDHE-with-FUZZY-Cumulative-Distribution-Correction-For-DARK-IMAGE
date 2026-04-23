"""
image_io.py
-----------
Image loading, saving, and channel utilities.
Uses Pillow only for I/O — no OpenCV.
"""

from PIL import Image
import numpy as np


def load_image(path):
    """
    Load image as (H, W, 3) uint8 RGB numpy array.
    """
    img = Image.open(path).convert('RGB')
    return np.array(img, dtype=np.uint8)


def save_image(array, path):
    """
    Save a numpy array as an image file.
    Works for both grayscale (H, W) and color (H, W, 3).
    """
    arr = np.clip(array, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        Image.fromarray(arr, mode='L').save(path)
    else:
        Image.fromarray(arr, mode='RGB').save(path)


def split_channels(img):
    """
    Split (H, W, 3) RGB array into three (H, W) channel arrays.
    Returns: r, g, b  — each a (H, W) uint8 array
    """
    return (img[:, :, 0].copy(),
            img[:, :, 1].copy(),
            img[:, :, 2].copy())


def merge_channels(r, g, b):
    """
    Merge three (H, W) channel arrays into a (H, W, 3) uint8 RGB array.
    """
    return np.stack([r, g, b], axis=2).astype(np.uint8)
