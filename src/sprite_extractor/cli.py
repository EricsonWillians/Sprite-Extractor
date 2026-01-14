import argparse
import sys
import cv2
import logging
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

from .models import ExtractionConfig, SpriteMetadata
from .exceptions import SpriteExtractorError
from .image_ops import load_image, preprocess_image, auto_crop_sprite
from .detectors import ContourDetector, GridDetector
from .analysis import SpriteAnalyzer
from .io import save_sprite, save_metadata

# Setup rich console
console = Console()

def setup_logging(debug: bool = False):
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)]
    )

def parse_args():
    parser = argparse.ArgumentParser(
        description="Advanced sprite sheet extractor with multiple processing options.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument("input_image", type=str, help="Path to input sprite sheet.")
    parser.add_argument("output_dir", type=str, help="Directory to save extracted sprites.")
    
    parser.add_argument("--format", type=str, choices=['png', 'jpg', 'webp'], default='png', help="Output format.")
    parser.add_argument("--threshold", type=int, default=10, help="Binarization threshold (0-255).")
    parser.add_argument("--padding", type=int, default=0, help="Padding in pixels.")
    parser.add_argument("--min-size", type=int, default=5, help="Min sprite size.")
    parser.add_argument("--max-size", type=int, default=None, help="Max sprite size.")
    
    parser.add_argument("--grid-mode", action="store_true", help="Use grid-based extraction.")
    parser.add_argument("--grid-size", type=int, nargs=2, metavar=('W', 'H'), help="Grid cell size (W H).")
    
    parser.add_argument("--auto-crop", action="store_true", help="Auto crop empty space.")
    parser.add_argument("--metadata", action="store_true", help="Generate JSON metadata.")
    parser.add_argument("--invert", action="store_true", help="Invert threshold (use for white/light backgrounds).")
    parser.add_argument("--debug", action="store_true", help="Enable debug output.")
    
    return parser.parse_args()

def main():
    args = parse_args()
    setup_logging(args.debug)
    
    try:
        # Create config
        config = ExtractionConfig(
            input_image=args.input_image,
            output_dir=args.output_dir,
            format=args.format,
            threshold=args.threshold,
            padding=args.padding,
            min_size=args.min_size,
            max_size=args.max_size,
            grid_mode=args.grid_mode,
            grid_size=tuple(args.grid_size) if args.grid_size else None,
            auto_crop=args.auto_crop,
            metadata=args.metadata,
            debug=args.debug
        )
        
        # Validation
        if config.grid_mode and not config.grid_size:
            console.print("[red]Error: --grid-mode requires --grid-size (WIDTH HEIGHT)[/red]")
            sys.exit(1)

        # Ensure output dir exists
        out_path = Path(config.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        
        console.print(Panel(f"Starting Extraction\nInput: {config.input_image}\nOutput: {config.output_dir}", title="Sprite Extractor", border_style="blue"))

        # 1. Load Image
        with console.status("[bold green]Loading and preprocessing image..."):
            image = load_image(config.input_image)
            binary = preprocess_image(image, config.threshold, invert=getattr(args, 'invert', False))
            
        # 2. Detection
        extracted_data_list = []
        
        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            "[progress.percentage]{task.percentage:>3.0f}%",
            TimeElapsedColumn(),
            console=console
        ) as progress:
            
            if config.grid_mode:
                detector = GridDetector()
                regions = detector.find_sprites(image, config.grid_size)
                task = progress.add_task("Extracting (Grid)...", total=len(regions))
                
                for idx, (x, y, w, h) in enumerate(regions):
                    # Extract logic inline or moved to a helper? 
                    # Let's keep it simple here for now, borrowing logic from old extractor
                    # Apply padding
                    x_pad = max(x - config.padding, 0)
                    y_pad = max(y - config.padding, 0)
                    w_pad = min(w + 2 * config.padding, image.shape[1] - x_pad)
                    h_pad = min(h + 2 * config.padding, image.shape[0] - y_pad)
                    
                    sprite = image[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad].copy()
                    if config.auto_crop:
                        sprite = auto_crop_sprite(sprite)
                        
                    if sprite.size > 0:
                        # We need to calculate signature for dedup/analysis regardless of mode
                        # Create temporary structure compatible with analyzer
                        extracted_data_list.append({
                            'sprite': sprite,
                            'x': x,
                            'y': y,
                            'width': w, 
                            'height': h,
                            'area': w*h,
                            # Defer signature calculation to next step if we want to show separate progress?
                            # Or do it here. Let's do it here for simplicity of data flow.
                            'signature': SpriteAnalyzer().calculate_sprite_signature(sprite)
                        })
                    progress.update(task, advance=1)
                    
            else:
                detector = ContourDetector()
                contours = detector.find_sprites(binary, config.min_size, config.max_size)
                task = progress.add_task("Extracting (Contours)...", total=len(contours))
                
                for contour in contours:
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    x_pad = max(x - config.padding, 0)
                    y_pad = max(y - config.padding, 0)
                    w_pad = min(w + 2 * config.padding, image.shape[1] - x_pad)
                    h_pad = min(h + 2 * config.padding, image.shape[0] - y_pad)
                    
                    sprite = image[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad].copy()
                    if config.auto_crop:
                        sprite = auto_crop_sprite(sprite)
                        
                    if sprite.size > 0:
                        extracted_data_list.append({
                            'sprite': sprite,
                            'x': x,
                            'y': y,
                            'width': w,
                            'height': h,
                            'area': w*h,
                            'signature': SpriteAnalyzer().calculate_sprite_signature(sprite)
                        })
                    progress.update(task, advance=1)

            # 3. Deduplication (Professional Mode)
            console.print("[yellow]Analyzing for duplicates...[/yellow]")
            analyzer = SpriteAnalyzer()
            unique_data = analyzer.remove_duplicates(extracted_data_list)
            
            # 4. Saving
            save_task = progress.add_task("Saving sprites...", total=len(unique_data))
            final_metadata = []
            
            for idx, data in enumerate(unique_data, 1):
                filename = f"sprite_{idx:04d}.{config.format}"
                filepath = out_path / filename
                
                if save_sprite(data['sprite'], str(filepath), config.format):
                    final_metadata.append(SpriteMetadata(
                        index=idx,
                        x=data['x'],
                        y=data['y'],
                        width=data['width'],
                        height=data['height'],
                        area=data['area'],
                        filename=filename
                    ))
                progress.update(save_task, advance=1)

        # 5. Validation & Summary
        issues = analyzer.validate_sprites(final_metadata)
        if issues:
            console.print(Panel("\n".join(issues), title="Validation Issues", border_style="yellow"))
        else:
            console.print("[green]Validation passed: No issues found.[/green]")

        if config.metadata:
            save_metadata(final_metadata, config.output_dir, config)
            
        # Summary Table
        table = Table(title="Extraction Summary")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Total Sprites Found", str(len(final_metadata)))
        if final_metadata:
            avg_w = sum(s.width for s in final_metadata) / len(final_metadata)
            avg_h = sum(s.height for s in final_metadata) / len(final_metadata)
            table.add_row("Average Size", f"{avg_w:.1f}x{avg_h:.1f}")
        
        console.print(table)
        console.print(f"[bold green]Done! Saved to {config.output_dir}[/bold green]")

    except SpriteExtractorError as e:
        console.print(f"[bold red]Extraction Failed:[/bold red] {e}")
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]Unexpected Error:[/bold red] {e}")
        if args.debug:
            logging.exception("Traceback:")
        sys.exit(1)

if __name__ == "__main__":
    main()
