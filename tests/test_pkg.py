import unittest
import numpy as np
import cv2
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from sprite_extractor.image_ops import preprocess_image, auto_crop_sprite
from sprite_extractor.detectors import GridDetector, ContourDetector
from sprite_extractor.models import ExtractionConfig
from sprite_extractor.io import save_sprite

class TestSpriteExtractor(unittest.TestCase):
    def setUp(self):
        # Create a synthetic image (100x100), black background
        self.image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Draw a white square (sprite) at 10,10 size 20x20
        cv2.rectangle(self.image, (10, 10), (30, 30), (255, 255, 255), -1)
        
        # Draw another one at 60,60 size 20x20
        cv2.rectangle(self.image, (60, 60), (80, 80), (255, 255, 255), -1)

    def test_preprocess(self):
        binary = preprocess_image(self.image)
        self.assertEqual(binary.shape, (100, 100))
        self.assertTrue(np.any(binary > 0))

    def test_grid_detector(self):
        detector = GridDetector()
        # detecting 50x50 grids
        regions = detector.find_sprites(self.image, (50, 50))
        # Should find at least 2 regions (top-left and bottom-right quadrants)
        self.assertTrue(len(regions) >= 2)

    def test_contour_detector(self):
        binary = preprocess_image(self.image)
        detector = ContourDetector()
        # Contours should extract the two squares
        contours = detector.find_sprites(binary, min_size=5, max_size=None)
        self.assertTrue(len(contours) >= 2)

    def test_auto_crop(self):
        # Create a 20x20 image with a 10x10 square in center
        sprite = np.zeros((20, 20), dtype=np.uint8)
        sprite[5:15, 5:15] = 255
        cropped = auto_crop_sprite(sprite)
        self.assertEqual(cropped.shape, (10, 10))

    def test_save_sprite(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.png"
            res = save_sprite(self.image, str(path), 'png')
            self.assertTrue(res)
            self.assertTrue(path.exists())

if __name__ == '__main__':
    unittest.main()
