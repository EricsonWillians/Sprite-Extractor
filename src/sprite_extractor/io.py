import cv2
import json
import logging
from pathlib import Path
from typing import List, Any
import numpy as np

from .models import SpriteMetadata, ExtractionConfig

logger = logging.getLogger(__name__)

def save_sprite(sprite: np.ndarray, filename: str, format: str) -> bool:
    """
    Save sprite with format handling.
    """
    try:
        # Create parent directory if it doesn't exist? 
        # Usually handled by caller, but good to ensure.
        Path(filename).parent.mkdir(parents=True, exist_ok=True)

        if format == 'png':
            cv2.imwrite(filename, sprite, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        elif format == 'jpg':
            cv2.imwrite(filename, sprite, [cv2.IMWRITE_JPEG_QUALITY, 95])
        elif format == 'webp':
            cv2.imwrite(filename, sprite, [cv2.IMWRITE_WEBP_QUALITY, 95])
        else:
            # Fallback
            cv2.imwrite(filename, sprite)
        return True
    except Exception as e:
        logger.error(f"Failed to save sprite {filename}: {e}")
        return False

def save_metadata(metadata: List[SpriteMetadata], output_dir: str, config: ExtractionConfig):
    """
    Save sprite metadata to JSON file.
    """
    metadata_file = Path(output_dir) / "sprites_metadata.json"
    
    # Convert config to dict, handling non-serializable types if any
    config_dict = {
        k: v for k, v in vars(config).items() 
        if k != "input_image" and k != "output_dir" # Exclude paths if redundant or strictly internal
    }
    # Add paths back if needed, or keep clean. Let's keep a subset.
    config_dict['format'] = config.format
    config_dict['threshold'] = config.threshold
    config_dict['padding'] = config.padding
    config_dict['min_size'] = config.min_size
    config_dict['max_size'] = config.max_size
    config_dict['grid_mode'] = config.grid_mode
    if config.grid_size:
        config_dict['grid_size'] = config.grid_size
    config_dict['auto_crop'] = config.auto_crop

    metadata_dict = {
        "sprites": [
            {
                "index": s.index,
                "x": s.x,
                "y": s.y,
                "width": s.width,
                "height": s.height,
                "area": s.area,
                "filename": s.filename,
                # Signature is usually too verbose for generic metadata, but can be added if needed
            } 
            for s in metadata
        ],
        "total_sprites": len(metadata),
        "extraction_mode": "grid" if config.grid_mode else "contour",
        "settings": config_dict
    }
    
    try:
        with open(metadata_file, 'w') as f:
            json.dump(metadata_dict, f, indent=2)
        logger.info(f"Saved metadata to {metadata_file}")
    except Exception as e:
        logger.error(f"Failed to save metadata: {e}")
