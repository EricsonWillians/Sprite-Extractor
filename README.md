# Sprite Extractor

A professional sprite extraction tool utilizing advanced computer vision for robust analysis. Now modular and more powerful.

## Features

- **Advanced Detection**: Contour-based and Grid-based sprite extraction.
- **Smart Deduplication**: Uses Perceptual Hashing (pHash), Histograms, and Shape analysis to remove duplicates.
- **Rich CLI**: Beautiful terminal output with progress bars and summary tables.
- **Modular**: Properly structured Python package for easy integration.

## Installation

```bash
# Clone the repository
git clone https://github.com/ericsonwillians/sprite-extractor.git
cd sprite-extractor

# Install with Poetry
poetry install
```

## Usage

### basic Command

```bash
poetry run sprite-extractor input_sheet.png output_folder/
```

### Advanced Options

```bash
poetry run sprite-extractor input.png output/ \
    --threshold 15 \        # Adjust sensitivity
    --min-size 10 \         # Ignore tiny artifacts
    --padding 2 \           # Add padding around sprites
    --auto-crop \           # Crop empty space from extracted sprites
    --format webp           # Save as optimized WebP
```

### Grid Mode

If your sprites are in a fixed grid:

```bash
poetry run sprite-extractor input.png output/ --grid-mode --grid-size 64 64
```

## Development

The project structure has been modularized:

- `src/sprite_extractor/`: Main package
  - `detectors.py`: Detection algorithms
  - `analysis.py`: Duplicate removal and validation
  - `image_ops.py`: Image processing
  - `cli.py`: Command line interface

To run tests:
```bash
poetry run pytest
```

## License

MIT