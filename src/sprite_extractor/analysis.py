import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
from .models import SpriteMetadata

class SpriteAnalyzer:
    def calculate_sprite_signature(self, sprite: np.ndarray) -> Dict[str, Any]:
        """Calculate comprehensive sprite signature for accurate duplicate detection"""
        # Convert to grayscale if needed
        if len(sprite.shape) > 2:
            if sprite.shape[2] == 4:  # RGBA
                # Use alpha channel and RGB information
                alpha = sprite[:, :, 3]
                rgb = cv2.cvtColor(sprite[:, :, :3], cv2.COLOR_BGR2GRAY)
                gray = cv2.addWeighted(alpha, 0.7, rgb, 0.3, 0)
            else:  # RGB
                gray = cv2.cvtColor(sprite, cv2.COLOR_BGR2GRAY)
        else:
            gray = sprite.copy()

        # Normalize size for consistent comparison
        normalized = cv2.resize(gray, (64, 64))
        
        # Calculate multiple signatures for robust comparison
        signatures = {
            # Perceptual hash (robust to minor variations)
            'phash': self._calculate_phash(normalized),
            
            # Histogram signature
            'histogram': cv2.calcHist([normalized], [0], None, [16], [0, 256]).flatten(),
            
            # Edge signature using Canny
            'edges': cv2.Canny(normalized, 100, 200).sum(),
            
            # Shape moments
            'moments': cv2.HuMoments(cv2.moments(normalized)).flatten(),
            
            # Original dimensions
            'dimensions': sprite.shape[:2]
        }
        
        return signatures

    def _calculate_phash(self, image: np.ndarray, hash_size: int = 8) -> bytes:
        """Calculate perceptual hash of the image"""
        # Resize to 64x64
        resized = cv2.resize(image, (64, 64))
        
        # Calculate DCT
        dct = cv2.dct(np.float32(resized))
        
        # Extract top-left 8x8 DCT coefficients
        dct_low = dct[:hash_size, :hash_size]
        
        # Calculate median value
        med = np.median(dct_low)
        
        # Create hash
        return (dct_low > med).tobytes()

    def remove_duplicates(self, extracted_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Professional-grade duplicate removal using multiple criteria"""
        if not extracted_data:
            return []
            
        unique_sprites = []
        num_sprites = len(extracted_data)
        
        # Create similarity matrix
        similarity_matrix = np.zeros((num_sprites, num_sprites))
        
        # Calculate similarity scores
        for i in range(num_sprites):
            for j in range(i + 1, num_sprites):
                similarity = self._calculate_similarity_score(
                    extracted_data[i]['signature'],
                    extracted_data[j]['signature']
                )
                similarity_matrix[i, j] = similarity
                similarity_matrix[j, i] = similarity
        
        # Track processed sprites
        processed = set()
        
        # Group similar sprites
        for i in range(num_sprites):
            if i in processed:
                continue
                
            # Find all sprites similar to current sprite
            # CRITICAL: Only merge if they also spatially overlap significantly!
            # Otherwise we merge different frames of an animation or grid.
            
            candidates = []
            rect1 = (extracted_data[i]['x'], extracted_data[i]['y'], 
                    extracted_data[i]['width'], extracted_data[i]['height'])
            area1 = extracted_data[i]['area']

            for j in range(num_sprites):
                if i == j: continue
                
                # Check visual similarity first (matrix is precomputed)
                if similarity_matrix[i, j] > 0.85:
                    # Verify spatial overlap
                    rect2 = (extracted_data[j]['x'], extracted_data[j]['y'], 
                            extracted_data[j]['width'], extracted_data[j]['height'])
                    area2 = extracted_data[j]['area']
                    
                    # Calculate intersection
                    x_overlap = max(0, min(rect1[0] + rect1[2], rect2[0] + rect2[2]) - max(rect1[0], rect2[0]))
                    y_overlap = max(0, min(rect1[1] + rect1[3], rect2[1] + rect2[3]) - max(rect1[1], rect2[1]))
                    intersection = x_overlap * y_overlap
                    
                    # If overlap is > 50% of the smaller sprite, consider them duplicates
                    if intersection > 0.5 * min(area1, area2):
                        candidates.append(j)

            similar_indices = np.array(candidates)
            
            if len(similar_indices) > 0:
                # Get the best quality sprite from the group
                # Include the current sprite 'i' in the group comparison
                group_indices = np.append(similar_indices, i)
                group_sprites = [extracted_data[idx] for idx in group_indices]
                
                best_sprite = self._select_best_sprite(group_sprites)
                unique_sprites.append(best_sprite)
                
                # Mark all similar sprites as processed
                processed.update(group_indices)
                processed.add(i)
            else:
                unique_sprites.append(extracted_data[i])
                processed.add(i)
        
        return unique_sprites

    def _calculate_similarity_score(self, sig1: Dict[str, Any], sig2: Dict[str, Any]) -> float:
        """Calculate comprehensive similarity score between two sprites"""
        # Initialize weights for different features
        weights = {
            'phash': 0.4,
            'histogram': 0.2,
            'edges': 0.1,
            'moments': 0.2,
            'dimensions': 0.1
        }
        
        scores = []
        
        # Compare perceptual hashes
        phash_sim = np.count_nonzero(np.frombuffer(sig1['phash'], dtype=np.bool_) == 
                                   np.frombuffer(sig2['phash'], dtype=np.bool_)) / (8 * 8)
        scores.append(('phash', phash_sim))
        
        # Compare histograms using correlation
        hist_sim = cv2.compareHist(
            np.float32(sig1['histogram']).reshape(-1, 1),
            np.float32(sig2['histogram']).reshape(-1, 1),
            cv2.HISTCMP_CORREL
        )
        scores.append(('histogram', max(0, hist_sim)))
        
        # Compare edge signatures
        edge_sim = 1 - min(1, abs(float(sig1['edges']) - float(sig2['edges'])) / max(float(sig1['edges']), float(sig2['edges']))) if max(sig1['edges'], sig2['edges']) > 0 else 1
        scores.append(('edges', edge_sim))
        
        # Compare moments
        moments_sim = 1 - min(1, np.linalg.norm(sig1['moments'] - sig2['moments']))
        scores.append(('moments', moments_sim))
        
        # Compare dimensions
        prod1 = np.prod(sig1['dimensions'])
        prod2 = np.prod(sig2['dimensions'])
        if max(prod1, prod2) > 0:
            dim_sim = 1 - min(1, abs(prod1 - prod2) / max(prod1, prod2))
        else:
            dim_sim = 1
        scores.append(('dimensions', dim_sim))
        
        # Calculate weighted average
        final_score = sum(weights[name] * score for name, score in scores)
        
        return final_score

    def _select_best_sprite(self, sprites: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Select the best quality sprite from a group of similar sprites"""
        if len(sprites) == 1:
            return sprites[0]
            
        # Score each sprite based on quality metrics
        scored_sprites = []
        max_area = max(s['area'] for s in sprites)
        
        for sprite in sprites:
            score = 0.0
            
            # Factor 1: Area (prefer larger sprites)
            area = sprite['area']
            score += 0.4 * (area / max_area) if max_area > 0 else 0
            
            # Factor 2: Edge clarity
            edges = cv2.Canny(sprite['sprite'], 100, 200)
            edge_density = np.count_nonzero(edges) / area if area > 0 else 0
            score += 0.3 * edge_density
            
            # Factor 3: Position (prefer sprites closer to top-left)
            # Assuming standard 1080p-ish input for normalization divisor, 
            # or just relative comparison. The original code used a hardcoded 480x480?
            # Let's just favor smaller distance from origin.
            x, y = sprite['x'], sprite['y']
            dist = np.sqrt(x*x + y*y)
            # heuristic: inverse distance
            score += 0.3 * (1.0 / (1.0 + dist * 0.001))
            
            scored_sprites.append((score, sprite))
        
        # Return sprite with highest score
        return max(scored_sprites, key=lambda x: x[0])[1]

    def validate_sprites(self, metadata: List[SpriteMetadata]) -> List[str]:
        """Validate extracted sprites and return list of issues."""
        issues = []
        if not metadata:
            return ["No sprites were extracted!"]
            
        # Check for overlapping sprites
        for i, sprite1 in enumerate(metadata):
            for sprite2 in metadata[i+1:]:
                rect1 = (sprite1.x, sprite1.y, sprite1.x + sprite1.width, sprite1.y + sprite1.height)
                rect2 = (sprite2.x, sprite2.y, sprite2.x + sprite2.width, sprite2.y + sprite2.height)
                
                if (rect1[0] < rect2[2] and rect1[2] > rect2[0] and
                    rect1[1] < rect2[3] and rect1[3] > rect2[1]):
                    issues.append(f"Sprites {sprite1.index} and {sprite2.index} overlap")
        
        # Check for unusually small or large sprites
        sizes = [s.area for s in metadata]
        if sizes:
            mean_size = np.mean(sizes)
            std_size = np.std(sizes)
            
            for sprite in metadata:
                if abs(sprite.area - mean_size) > 3 * std_size:
                    issues.append(f"Sprite {sprite.index} has unusual size: {sprite.width}x{sprite.height}")
        
        return issues
