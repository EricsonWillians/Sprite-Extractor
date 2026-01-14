import cv2
import numpy as np
from pathlib import Path
from .exceptions import ImageLoadError

def load_image(path: str) -> np.ndarray:
    """
    Load an image from disk.
    
    Args:
        path: Path to the image file.
        
    Returns:
        The loaded image as a numpy array.
        
    Raises:
        ImageLoadError: If the file does not exist or cannot be loaded.
    """
    image_path = Path(path)
    if not image_path.exists():
        raise ImageLoadError(f"Image not found: {path}")
        
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ImageLoadError(f"Failed to load image: {path}")
        
    return image

def preprocess_image(image: np.ndarray, threshold: int = 10, invert: bool = False) -> np.ndarray:
    """
    Enhanced preprocessing optimized for sprite sheets with complex shapes.
    
    Args:
        image: Input image array.
        threshold: Binarization threshold adjustment.
        invert: If True, assumes light background (white) and inverts threshold logic.
        
    Returns:
        Binary mask of the image.
    """
    if len(image.shape) == 2:  # Grayscale
        alpha = image
    elif image.shape[2] == 4:  # RGBA
        # Use alpha channel but also consider RGB values for semi-transparent pixels
        alpha = image[:, :, 3]
        if invert:
            # If inverting (light background), we assume alpha IS proper opacity, 
            # but usually invert is for RGB images with white background.
            # For RGBA, we usually trust alpha. But let's keep logic consistent.
            pass
        
        rgb = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        # Combine alpha with RGB information
        alpha = cv2.addWeighted(alpha, 0.7, rgb, 0.3, 0)
    elif image.shape[2] == 3:  # RGB
        alpha = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image format with {image.shape[2]} channels")

    # Normalize alpha channel
    alpha = cv2.normalize(alpha, None, 0, 255, cv2.NORM_MINMAX)

    # Apply bilateral filter to reduce noise while preserving edges
    alpha = cv2.bilateralFilter(alpha, 9, 75, 75)

    if invert:
        # Smart Background Removal using FloodFill
        # Assumes the corners are background.
        h, w = alpha.shape
        # Mask must be 2 pixels larger than image
        mask = np.zeros((h + 2, w + 2), np.uint8)
        
        # Floodfill flags: 4 connectivity, write to mask only, fixed range
        # Value 255 in mask means "background found"
        flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
        
        # Tolerance for background color variation (e.g. jpeg artifacts)
        diff = (5, 5, 5, 5) if len(image.shape) > 2 else (5,)
        
        # Seed points: corners
        seeds = [(0, 0), (0, h-1), (w-1, 0), (w-1, h-1)]
        
        # We run floodFill on the original (gray/alpha) image to determine continuity
        for seed in seeds:
            # Check if seed is already processed to save time
            if mask[seed[1]+1, seed[0]+1] == 0:
                try:
                    cv2.floodFill(alpha, mask, seed, 0, loDiff=5, upDiff=5, flags=flags)
                except Exception:
                    pass

        # Crop mask to image size
        mask_roi = mask[1:-1, 1:-1]
        
        # Mask has 255 for background, 0 for foreground.
        # We want binary mask: Foreground=255, Background=0.
        binary = cv2.bitwise_not(mask_roi)
        
    else:
        # Create binary mask using Otsu's method
        _, binary = cv2.threshold(alpha, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Enhance edges
    kernel_edge = np.ones((2,2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel_edge)

    # Clean up noise
    kernel_clean = np.ones((2,2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_clean)

    return binary

def auto_crop_sprite(sprite: np.ndarray) -> np.ndarray:
    """
    Automatically crop empty space around sprite.
    
    Args:
        sprite: The sprite image.
        
    Returns:
        Cropped sprite image.
    """
    if len(sprite.shape) == 4:  # RGBA
        mask = sprite[:, :, 3] > 0
    elif len(sprite.shape) == 2: # Grayscale
        mask = sprite > 0
    else:  # RGB
        mask = cv2.cvtColor(sprite, cv2.COLOR_BGR2GRAY) > 0
        
    if not np.any(mask):  # If sprite is empty
        return sprite
        
    # Find bounds of non-empty region
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]
    
    return sprite[ymin:ymax+1, xmin:xmax+1]
