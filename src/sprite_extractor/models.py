from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any, Union
import numpy as np

@dataclass
class ExtractionConfig:
    """Configuration for sprite extraction process."""
    input_image: str
    output_dir: str
    format: str = 'png'
    threshold: int = 10
    padding: int = 0
    min_size: int = 5
    max_size: Optional[int] = None
    grid_mode: bool = False
    grid_size: Optional[Tuple[int, int]] = None
    auto_crop: bool = False
    metadata: bool = False
    debug: bool = False

@dataclass
class SpriteMetadata:
    """Metadata for an extracted sprite."""
    index: int
    x: int
    y: int
    width: int
    height: int
    area: int
    filename: str
    signature: Optional[Dict[str, Any]] = field(default=None, repr=False)
