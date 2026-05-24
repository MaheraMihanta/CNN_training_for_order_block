"""
MT5 WebSocket Server
Handles communication between MetaTrader 5 and Python trading engine
Based on existing Trading_bot_rejection.ipynb implementation
"""

import asyncio
import websockets
import json
import logging
from typing import Dict, Set, Optional, Callable
from datetime import datetime
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from mt5_integration.core.data_structures import Tick, Candle

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MT5WebSocketServer:
    """WebSocket server for MT5 communication"""
    
    def __init__(self, 
                 host: str = 'localhost', 
                 port: int = 8080,
                 on_tick: Optional[Callable] = None,
                 on_bar_open: Optional[Callable] = None,
                 on_bar_close: Optional[Callable] = None):
        """
        Args:
            host: Server host
            port: Server port
            on_tick: Callback for tick events
            on_bar_open: Callback for bar open events
            on_bar_close: Callback for bar close events
        """
        self.host = host
        self.port = port
        self.clients: Set[websockets.WebSocketServerProtocol] = set()
        self.processed_sessions: Set[str] = set()
        self.message_count = 0
        
        # Callbacks
        self.on_tick = on_tick
        self.on_bar_open = on_bar_open
        self.on_bar_close = on_bar_close
        
        # Timeframe message tracking (for filtering duplicate messages)
        self.timeframe_message_count: Dict[str, int] = {
            'M1': 0,
            'M5': 0,
            'M15': 0,
            'M30': 0,
            'H1': 0,
            'H4': 0,
            'D1': 0
        }
        
        logger.info(f"MT5WebSocketServer initialized: {host}:{port}")
    
    async def handler(self, websocket, path):
        """Handle WebSocket connection"""
        client_address = websocket.remote_address
        logger.info(f"Client connected: {client_address}")
        
        self.clients.add(websocket)
        
        try:
            async for message in websocket:
                await self.process_message(websocket, message)
        except websockets.exceptions.ConnectionClosedError as e:
            logger.warning(f"Connection closed: {client_address} - {e}")
        except Exception as e:
            logger.error(f"Error handling client {client_address}: {e}", exc_info=True)
        finally:
            self.clients.remove(websocket)
            logger.info(f"Client disconnected: {client_address}")
    
    async def process_message(self, websocket, message: str):
        """
        Process incoming message from MT5
        
        Message formats:
        - TICK;SYMBOL;TIMESTAMP;BID;ASK;LAST;FLAGS
        - BAR_OPEN;SYMBOL;TIMEFRAME;TIMESTAMP;OPEN;HIGH;LOW;CLOSE;VOLUME
        - BAR_CLOSE;SYMBOL;TIMEFRAME;TIMESTAMP;OPEN;HIGH;LOW;CLOSE;VOLUME
        - TRAME;SESSION_ID (bit trame for multiple timeframes)
        """
        self.message_count += 1
        
        try:
            parts = message.strip().split(';')
            msg_type = parts[0].upper()
            
            if msg_type == 'TICK':
                await self._handle_tick(parts)
            elif msg_type == 'BAR_OPEN':
                await self._handle_bar_open(parts)
            elif msg_type == 'BAR_CLOSE':
                await self._handle_bar_close(parts)
            elif msg_type.isdigit():
                # Bit trame format (from jupyter notebook)
                await self._handle_bit_trame(websocket, message)
            else:
                logger.warning(f"Unknown message type: {msg_type}")
            
            # Send acknowledgment
            await websocket.send(f"ACK;{self.message_count}")
            
        except Exception as e:
            logger.error(f"Error processing message: {e}", exc_info=True)
            await websocket.send(f"ERROR;{str(e)}")
    
    async def _handle_tick(self, parts: list):
        """Handle TICK message"""
        try:
            tick = Tick(
                symbol=parts[1],
                time=int(parts[2]),
                bid=float(parts[3]),
                ask=float(parts[4]),
                last=float(parts[5]),
                volume=int(parts[6]) if len(parts) > 6 else 0,
                flags=int(parts[7]) if len(parts) > 7 else 0
            )
            
            logger.debug(f"Tick received: {tick}")
            
            if self.on_tick:
                await self.on_tick(tick)
                
        except (IndexError, ValueError) as e:
            logger.error(f"Error parsing TICK message: {e}")
    
    async def _handle_bar_open(self, parts: list):
        """Handle BAR_OPEN message"""
        try:
            symbol = parts[1]
            timeframe = parts[2]
            
            candle = Candle(
                time=int(parts[3]),
                open=float(parts[4]),
                high=float(parts[5]),
                low=float(parts[6]),
                close=float(parts[7]),
                volume=int(parts[8]) if len(parts) > 8 else 0
            )
            
            logger.info(f"Bar opened: {symbol} {timeframe} - {candle}")
            
            if self.on_bar_open:
                await self.on_bar_open(symbol, timeframe, candle)
                
        except (IndexError, ValueError) as e:
            logger.error(f"Error parsing BAR_OPEN message: {e}")
    
    async def _handle_bar_close(self, parts: list):
        """Handle BAR_CLOSE message"""
        try:
            symbol = parts[1]
            timeframe = parts[2]
            
            candle = Candle(
                time=int(parts[3]),
                open=float(parts[4]),
                high=float(parts[5]),
                low=float(parts[6]),
                close=float(parts[7]),
                volume=int(parts[8]) if len(parts) > 8 else 0
            )
            
            logger.info(f"Bar closed: {symbol} {timeframe} - {candle}")
            
            if self.on_bar_close:
                await self.on_bar_close(symbol, timeframe, candle)
                
        except (IndexError, ValueError) as e:
            logger.error(f"Error parsing BAR_CLOSE message: {e}")
    
    async def _handle_bit_trame(self, websocket, message: str):
        """
        Handle bit trame format (from jupyter notebook)
        Format: TRAME_BITS;SESSION_ID
        """
        try:
            trame_bits, session_id = message.strip().split(";")
            trame_bits = int(trame_bits)
            
            logger.info(f"Bit trame received: {trame_bits}, Session: {session_id}")
            
            # Check if session already processed
            if session_id in self.processed_sessions:
                logger.debug(f"Session {session_id} already processed, skipping")
                return
            
            # Add to processed sessions
            self.processed_sessions.add(session_id)
            
            # Parse bit trame to determine which timeframes have new bars
            timeframes_to_check = self._parse_bit_trame(trame_bits)
            
            logger.info(f"Timeframes to check: {timeframes_to_check}")
            
            # Process each timeframe
            for tf_label, should_check in timeframes_to_check.items():
                if should_check:
                    self.timeframe_message_count[tf_label] += 1
                    
                    # Wait for 2nd message before processing (from jupyter logic)
                    if self.timeframe_message_count[tf_label] >= 2:
                        logger.info(f"Processing timeframe {tf_label} after {self.timeframe_message_count[tf_label]} messages")
                        
                        # Trigger bar close callback
                        if self.on_bar_close:
                            # Create dummy candle - actual data should come from candle manager
                            await self.on_bar_close(None, tf_label, None)
                    else:
                        logger.debug(f"Waiting for 2nd message for timeframe {tf_label}")
            
            # Send confirmation
            await websocket.send(f"Confirmation recue pour session: {session_id}")
            
        except ValueError as e:
            logger.error(f"Error parsing bit trame: {e}")
    
    def _parse_bit_trame(self, trame_bits: int) -> Dict[str, bool]:
        """
        Parse bit trame to determine which timeframes have new bars
        
        Bit positions (from jupyter notebook):
        - Bit 0 (0b1): M1
        - Bit 1 (0b10): M5
        - Bit 2 (0b100): M15
        - Bit 3 (0b1000): M30
        - Bit 4 (0b10000): H1
        - Bit 5 (0b100000): H4
        - Bit 6 (0b1000000): D1
        """
        return {
            'M1': (trame_bits & 0b1) != 0,
            'M5': (trame_bits & 0b10) != 0,
            'M15': (trame_bits & 0b100) != 0,
            'M30': (trame_bits & 0b1000) != 0,
            'H1': (trame_bits & 0b10000) != 0,
            'H4': (trame_bits & 0b100000) != 0,
            'D1': (trame_bits & 0b1000000) != 0
        }
    
    async def send_signal(self, 
                         action: str,
                         symbol: str,
                         entry: float,
                         stop_loss: float,
                         take_profit: float,
                         lot_size: float):
        """
        Send trading signal to MT5
        
        Args:
            action: 'BUY' or 'SELL'
            symbol: Trading symbol
            entry: Entry price
            stop_loss: Stop loss price
            take_profit: Take profit price
            lot_size: Position size
        """
        message = f"SIGNAL;{action};{symbol};{entry:.5f};{stop_loss:.5f};{take_profit:.5f};{lot_size:.2f}"
        
        logger.info(f"Sending signal: {message}")
        
        # Send to all connected clients
        if self.clients:
            await asyncio.gather(
                *[client.send(message) for client in self.clients],
                return_exceptions=True
            )
        else:
            logger.warning("No clients connected to send signal")
    
    async def send_status(self, status: str, message: str = ""):
        """Send status message to MT5"""
        msg = f"STATUS;{status};{message}"
        
        if self.clients:
            await asyncio.gather(
                *[client.send(msg) for client in self.clients],
                return_exceptions=True
            )
    
    async def start(self):
        """Start the WebSocket server"""
        logger.info(f"Starting WebSocket server on {self.host}:{self.port}")
        
        async with websockets.serve(self.handler, self.host, self.port):
            logger.info("WebSocket server started successfully")
            await asyncio.Future()  # Run forever
    
    def run(self):
        """Run the server (blocking)"""
        try:
            asyncio.run(self.start())
        except KeyboardInterrupt:
            logger.info("Server stopped by user")
        except Exception as e:
            logger.error(f"Server error: {e}", exc_info=True)


async def test_server():
    """Test function for the WebSocket server"""
    
    async def on_tick_handler(tick: Tick):
        logger.info(f"Tick handler called: {tick}")
    
    async def on_bar_close_handler(symbol: Optional[str], timeframe: str, candle: Optional[Candle]):
        logger.info(f"Bar close handler called: {symbol} {timeframe}")
    
    # Create server
    server = MT5WebSocketServer(
        host='localhost',
        port=8080,
        on_tick=on_tick_handler,
        on_bar_close=on_bar_close_handler
    )
    
    # Start server
    await server.start()


if __name__ == '__main__':
    # Configure logging for testing
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger.info("Starting MT5 WebSocket Server test...")
    
    try:
        asyncio.run(test_server())
    except KeyboardInterrupt:
        logger.info("Test stopped by user")

# Made with Bob
