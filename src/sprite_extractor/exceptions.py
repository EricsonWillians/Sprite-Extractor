class SpriteExtractorError(Exception):
    """Base exception for sprite extractor errors."""
    pass

class ImageLoadError(SpriteExtractorError):
    """Raised when an image cannot be loaded."""
    pass

class ContoursDetectionError(SpriteExtractorError):
    """Raised when contour detection fails."""
    pass

class DuplicateDetectionError(SpriteExtractorError):
    """Raised when duplicate detection fails."""
    pass
