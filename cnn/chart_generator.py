"""
Chart Image Generator for CNN Training
Generates visual representations of candlestick charts with Order Blocks
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
import io
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class Candle:
    """Candle data structure"""
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: int
    tick_volume: int = 0
    spread: int = 0


class ChartImageGenerator:
    """Generate chart images for CNN training"""
    
    def __init__(self, image_size: Tuple[int, int] = (224, 224), dpi: int = 100):
        """
        Args:
            image_size: Output image size (width, height)
            dpi: DPI for matplotlib figure
        """
        self.image_size = image_size
        self.dpi = dpi
        
        # Calculate figure size to get desired image size
        self.fig_width = image_size[0] / dpi
        self.fig_height = image_size[1] / dpi
        
        logger.info(f"ChartImageGenerator initialized: size={image_size}, dpi={dpi}")
    
    def generate_chart_image(self, 
                            candles: List[Candle], 
                            order_block: Optional[Dict] = None,
                            show_volume: bool = False) -> np.ndarray:
        """
        Generate a candlestick chart image
        
        Args:
            candles: List of candles to plot
            order_block: Optional dict with OB info:
                - index: Position of OB in candles list
                - zone_high: Upper boundary of OB zone
                - zone_low: Lower boundary of OB zone
                - type: 'bullish' or 'bearish'
            show_volume: Whether to show volume bars
            
        Returns:
            numpy array of shape (height, width, 3) with values in [0, 1]
        """
        if not candles:
            raise ValueError("Cannot generate chart with empty candles list")
        
        # Create figure
        fig, ax = plt.subplots(figsize=(self.fig_width, self.fig_height), dpi=self.dpi)
        fig.patch.set_facecolor('#0a0a0a')  # Dark background
        ax.set_facecolor('#0a0a0a')
        
        # Plot candlesticks
        self._plot_candlesticks(ax, candles)
        
        # Highlight Order Block if provided
        if order_block:
            self._highlight_order_block(ax, order_block, len(candles))
        
        # Configure axes
        self._configure_axes(ax, candles)
        
        # Convert to numpy array
        image_array = self._fig_to_array(fig)
        
        plt.close(fig)
        
        return image_array
    
    def _plot_candlesticks(self, ax, candles: List[Candle]):
        """Plot candlestick chart"""
        for i, candle in enumerate(candles):
            # Determine color
            is_bullish = candle.close >= candle.open
            body_color = '#26a69a' if is_bullish else '#ef5350'  # Green/Red
            wick_color = body_color
            
            # Calculate body dimensions
            body_height = abs(candle.close - candle.open)
            body_bottom = min(candle.open, candle.close)
            
            # Draw candle body
            if body_height > 0:
                body = Rectangle(
                    (i - 0.3, body_bottom),
                    0.6,
                    body_height,
                    facecolor=body_color,
                    edgecolor=body_color,
                    linewidth=0.5
                )
                ax.add_patch(body)
            else:
                # Doji - draw a horizontal line
                ax.plot([i - 0.3, i + 0.3], [candle.close, candle.close],
                       color=body_color, linewidth=1.5)
            
            # Draw wicks
            ax.plot([i, i], [candle.low, body_bottom],
                   color=wick_color, linewidth=1, alpha=0.8)
            ax.plot([i, i], [body_bottom + body_height, candle.high],
                   color=wick_color, linewidth=1, alpha=0.8)
    
    def _highlight_order_block(self, ax, order_block: Dict, num_candles: int):
        """Highlight Order Block zone on chart"""
        ob_index = order_block['index']
        zone_high = order_block['zone_high']
        zone_low = order_block['zone_low']
        ob_type = order_block.get('type', 'bullish')
        
        # Choose color based on OB type
        if ob_type == 'bullish':
            color = '#26a69a'  # Green
            alpha = 0.2
        else:
            color = '#ef5350'  # Red
            alpha = 0.2
        
        # Draw OB zone rectangle
        ob_zone = Rectangle(
            (ob_index - 0.5, zone_low),
            1.0,
            zone_high - zone_low,
            facecolor=color,
            edgecolor=color,
            alpha=alpha,
            linewidth=2
        )
        ax.add_patch(ob_zone)
        
        # Draw horizontal lines for zone boundaries
        ax.axhline(y=zone_high, color=color, linestyle='--', 
                  linewidth=1, alpha=0.6, xmin=0, xmax=1)
        ax.axhline(y=zone_low, color=color, linestyle='--', 
                  linewidth=1, alpha=0.6, xmin=0, xmax=1)
    
    def _configure_axes(self, ax, candles: List[Candle]):
        """Configure chart axes"""
        # Set limits
        ax.set_xlim(-0.5, len(candles) - 0.5)
        
        # Calculate price range with padding
        all_highs = [c.high for c in candles]
        all_lows = [c.low for c in candles]
        price_range = max(all_highs) - min(all_lows)
        padding = price_range * 0.05
        
        ax.set_ylim(min(all_lows) - padding, max(all_highs) + padding)
        
        # Remove axes for cleaner image
        ax.axis('off')
        
        # Remove margins
        ax.margins(0)
    
    def _fig_to_array(self, fig) -> np.ndarray:
        """Convert matplotlib figure to numpy array"""
        # Save figure to buffer
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', 
                   pad_inches=0, facecolor=fig.get_facecolor())
        buf.seek(0)
        
        # Load image and convert to RGB
        img = Image.open(buf).convert('RGB')
        
        # Resize to target size
        img = img.resize(self.image_size, Image.Resampling.LANCZOS)
        
        # Convert to numpy array and normalize to [0, 1]
        img_array = np.array(img, dtype=np.float32) / 255.0
        
        buf.close()
        
        return img_array
    
    def generate_batch(self, 
                      candles_list: List[List[Candle]], 
                      order_blocks: List[Optional[Dict]] = None) -> np.ndarray:
        """
        Generate multiple chart images in batch
        
        Args:
            candles_list: List of candle lists
            order_blocks: Optional list of OB dicts (same length as candles_list)
            
        Returns:
            numpy array of shape (batch_size, height, width, 3)
        """
        if order_blocks is None:
            order_blocks = [None] * len(candles_list)
        
        if len(candles_list) != len(order_blocks):
            raise ValueError("candles_list and order_blocks must have same length")
        
        batch = []
        for candles, ob in zip(candles_list, order_blocks):
            img = self.generate_chart_image(candles, ob)
            batch.append(img)
        
        return np.array(batch)
    
    def save_image(self, image: np.ndarray, filepath: str):
        """
        Save image array to file
        
        Args:
            image: numpy array of shape (height, width, 3) with values in [0, 1]
            filepath: Path to save image
        """
        # Convert to uint8
        img_uint8 = (image * 255).astype(np.uint8)
        
        # Create PIL image and save
        img_pil = Image.fromarray(img_uint8)
        img_pil.save(filepath)
        
        logger.info(f"Image saved to {filepath}")


def test_chart_generator():
    """Test function for chart generator"""
    import random
    
    # Generate sample candles
    candles = []
    base_price = 2000.0
    current_price = base_price
    
    for i in range(50):
        # Random walk
        change = random.uniform(-5, 5)
        open_price = current_price
        close_price = current_price + change
        high_price = max(open_price, close_price) + random.uniform(0, 2)
        low_price = min(open_price, close_price) - random.uniform(0, 2)
        
        candle = Candle(
            time=i * 300,  # 5-minute candles
            open=open_price,
            high=high_price,
            low=low_price,
            close=close_price,
            volume=random.randint(100, 1000)
        )
        candles.append(candle)
        current_price = close_price
    
    # Create generator
    generator = ChartImageGenerator(image_size=(224, 224))
    
    # Generate image without OB
    print("Generating chart without Order Block...")
    img1 = generator.generate_chart_image(candles)
    generator.save_image(img1, 'test_chart_no_ob.png')
    print(f"Image shape: {img1.shape}, dtype: {img1.dtype}, range: [{img1.min():.3f}, {img1.max():.3f}]")
    
    # Generate image with bullish OB
    print("\nGenerating chart with bullish Order Block...")
    ob_bullish = {
        'index': 25,
        'zone_high': candles[25].high,
        'zone_low': candles[25].low,
        'type': 'bullish'
    }
    img2 = generator.generate_chart_image(candles, order_block=ob_bullish)
    generator.save_image(img2, 'test_chart_bullish_ob.png')
    
    # Generate image with bearish OB
    print("\nGenerating chart with bearish Order Block...")
    ob_bearish = {
        'index': 35,
        'zone_high': candles[35].high,
        'zone_low': candles[35].low,
        'type': 'bearish'
    }
    img3 = generator.generate_chart_image(candles, order_block=ob_bearish)
    generator.save_image(img3, 'test_chart_bearish_ob.png')
    
    # Test batch generation
    print("\nTesting batch generation...")
    batch = generator.generate_batch(
        [candles, candles, candles],
        [None, ob_bullish, ob_bearish]
    )
    print(f"Batch shape: {batch.shape}")
    
    print("\nTest complete!")


if __name__ == '__main__':
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    test_chart_generator()

# Made with Bob
