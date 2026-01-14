# Sprite Extractor Tutorial

Welcome to the Sprite Extractor! This guide will help you get the best results when ripping sprites from sheets.

## 1. Getting Started

Ensure you have installed the tool. You should have a sprite sheet image ready (e.g., `sheet.png`).

## 2. The Simple Way (Contour Mode)

Most modern sprite sheets have a transparent background. To extract sprites from these, simply run:

```bash
poetry run sprite-extractor sheet.png my_sprites/
```

This will:
1. Look for shapes in the image.
2. Cut them out.
3. Save them to `my_sprites/`.

## 3. Dealing with Noise

If the tool is picking up tiny specks of dust or noise, increase the `--min-size`:

```bash
poetry run sprite-extractor sheet.png my_sprites/ --min-size 20
```

## 4. Perfecting the Crop

Sometimes you want a little breathing room around your sprites. Use `--padding`:

```bash
poetry run sprite-extractor sheet.png my_sprites/ --padding 2
```

Or if the sprites have too much empty space, use `--auto-crop`:

```bash
poetry run sprite-extractor sheet.png my_sprites/ --auto-crop
```

## 5. Removing Duplicates

The tool automatically tries to remove duplicate sprites. If you find it's being too aggressive (removing sprites that are slightly different), you might want to check the debug output to understand why.

Currently, the deduplication is automatic. Typically, standard settings work best for pixel art.

## 6. Grid Mode (Old School Sheets)

For older games where sprites are in a fixed grid (like 32x32 tiles):

```bash
poetry run sprite-extractor sheet.png tiles/ --grid-mode --grid-size 32 32
```

## Troubleshooting

- **"No sprites found!"**: Try adjusting `--threshold`. Lower values (1-5) are better for clean images. Higher values (20+) for noisy backgrounds.
- **"Overlapping sprites"**: Your threshold might be too low, causing nearby sprites to merge into one big blob. Try increasing it.
