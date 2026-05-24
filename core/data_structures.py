"""
Shared data structures for MT5 integration
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Candle:
    """Candle/Bar data structure"""
    time: int
    open: float
    high: float
    low: float
    close: float
    volume: int
    tick_volume: int = 0
    spread: int = 0
    
    def __repr__(self):
        return f"Candle(time={self.time}, O={self.open:.5f}, H={self.high:.5f}, L={self.low:.5f}, C={self.close:.5f})"


@dataclass
class OrderBlock:
    """Order Block data structure"""
    index: int
    type: str  # 'bullish' or 'bearish'
    zone_high: float
    zone_low: float
    reference_candle_index: int
    quality_score: int
    formed_time: int
    fresh: bool = True
    retest_count: int = 0
    
    def __repr__(self):
        return f"OrderBlock({self.type}, zone=[{self.zone_low:.5f}, {self.zone_high:.5f}], score={self.quality_score})"


@dataclass
class TradingSignal:
    """Trading signal data structure"""
    symbol: str
    action: str  # 'BUY' or 'SELL'
    entry: float
    stop_loss: float
    take_profit: float
    lot_size: float
    order_block: OrderBlock
    confidence: float
    timestamp: int
    metadata: Optional[dict] = None
    
    def __repr__(self):
        return f"Signal({self.action} {self.symbol} @ {self.entry:.5f}, SL={self.stop_loss:.5f}, TP={self.take_profit:.5f})"


@dataclass
class Tick:
    """Tick data structure"""
    symbol: str
    time: int
    bid: float
    ask: float
    last: float
    volume: int
    flags: int = 0
    
    def __repr__(self):
        return f"Tick({self.symbol}, bid={self.bid:.5f}, ask={self.ask:.5f})"

# Made with Bob
