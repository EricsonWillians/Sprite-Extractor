import cv2
import numpy as np
from typing import List, Tuple, Optional, Any
from .models import SpriteMetadata
from .exceptions import ContoursDetectionError

class ContourDetector:
    def find_sprites(
        self,
        binary: np.ndarray,
        min_size: int,
        max_size: Optional[int]
    ) -> List[Any]:
        """Enhanced sprite detection with advanced filtering"""
        # First pass: Find all potential contours
        contours, hierarchy = cv2.findContours(
            binary,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_TC89_KCOS
        )
        
        # Process contours with hierarchy information
        filtered_contours = []
        if len(contours) > 0 and hierarchy is not None:
            hierarchy = hierarchy[0]
            
            for idx, (contour, hier) in enumerate(zip(contours, hierarchy)):
                x, y, w, h = cv2.boundingRect(contour)
                area = cv2.contourArea(contour)
                
                # Basic size filtering
                if w < min_size or h < min_size:
                    continue
                if max_size and (w > max_size or h > max_size):
                    continue
                
                # Calculate shape properties
                perimeter = cv2.arcLength(contour, True)
                if perimeter == 0:
                    continue
                
                complexity = len(cv2.approxPolyDP(contour, 0.02 * perimeter, True))
                hull_area = cv2.contourArea(cv2.convexHull(contour))
                solidity = area / hull_area if hull_area > 0 else 0
                
                # Extract the sprite region for content-based comparison logic later
                # We store necessary info in a dict for now
                
                contour_info = {
                    'contour': contour,
                    'area': area,
                    'complexity': complexity,
                    'solidity': solidity,
                    'bounds': (x, y, w, h),
                }
                
                if self._is_valid_sprite(contour_info, hier, contours):
                    filtered_contours.append(contour_info['contour'])
        
        # We return raw contours here; the extractor will do the actual cropping
        return filtered_contours

    def _is_valid_sprite(self, contour_info: dict, hierarchy: np.ndarray, all_contours: List[np.ndarray]) -> bool:
        """Validate if a contour represents a valid sprite"""
        area = contour_info['area']
        complexity = contour_info['complexity']
        solidity = contour_info['solidity']
        x, y, w, h = contour_info['bounds']
        
        # Basic shape validation
        is_valid = (
            area > 0.15 * w * h and
            complexity >= 4 and
            complexity <= 100 and
            solidity > 0.2 and
            0.1 <= w / h <= 10
        )
        
        if not is_valid:
            return False
        
        # Check hierarchy relationships
        parent_idx = hierarchy[3]
        if parent_idx != -1:
            parent_area = cv2.contourArea(all_contours[parent_idx])
            if parent_area > area * 1.5:
                return False
        
        return True

class GridDetector:
    def find_sprites(
        self,
        image: np.ndarray,
        grid_size: Tuple[int, int]
    ) -> List[Tuple[int, int, int, int]]:
        """Find sprites using grid-based detection"""
        height, width = image.shape[:2]
        grid_w, grid_h = grid_size
        
        sprites = []
        for y in range(0, height - grid_h + 1, grid_h):
            for x in range(0, width - grid_w + 1, grid_w):
                # Check if grid cell contains non-transparent pixels
                cell = image[y:y+grid_h, x:x+grid_w]
                if len(image.shape) == 4:  # RGBA
                    if np.any(cell[:, :, 3] > 0):
                        sprites.append((x, y, grid_w, grid_h))
                else:  # RGB
                    if np.any(cell > 0):
                        sprites.append((x, y, grid_w, grid_h))
                        
        return sprites
