"""
ASEE Data Handler Module
Responsible for fetching, preprocessing, and managing market data
with robust error handling and caching mechanisms.
"""

import logging
import asyncio
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import ccxt
from dataclasses import dataclass
from enum import Enum
import hashlib
import json

# Configure logging
logger = logging.getLogger(__name__)

class DataSource(Enum):
    """Supported data sources"""
    BINANCE = "binance"
    COINBASE = "coinbase"
    ALPACA = "alpaca"
    KRAKEN = "kraken"

@dataclass
class MarketDataRequest:
    """Data request structure with validation"""
    symbol: str
    timeframe: str
    start_date: datetime
    end_date: datetime
    source: DataSource
    
    def __post_init__(self):
        """Validate request parameters"""
        if not self.symbol:
            raise ValueError("Symbol cannot be empty")
        if self.start_date >= self.end_date:
            raise ValueError("Start date must be before end date")
        
        # Validate timeframe
        valid_timeframes = ['1m', '5m', '15m', '30m', '1h', '4h', '1d', '1w']
        if self.timeframe not in valid_timeframes:
            raise ValueError(f"Invalid timeframe. Must be one of {valid_timeframes}")

class DataHandler:
    """Robust data handler with caching and error recovery"""
    
    def __init__(self, cache_enabled: bool = True, max_retries: int = 3):
        """
        Initialize data handler with configurable parameters
        
        Args:
            cache_enabled: Whether to cache fetched data
            max_retries: Maximum number of retry attempts for failed requests
        """
        self.cache_enabled = cache_enabled
        self.max_retries = max_retries
        self.data_cache: Dict[str, pd.DataFrame] = {}
        self.exchange_connections: Dict[str, ccxt.Exchange] = {}
        
        # Initialize supported exchanges
        self._init_exchanges()
        logger.info("DataHandler initialized successfully")
    
    def _init_exchanges(self) -> None:
        """Initialize exchange connections with error handling"""
        exchange_configs = {
            'binance': {
                'rateLimit': 1200,
                'enableRateLimit': True,
                'options': {'defaultType': 'spot'}
            },
            'coinbase': {
                'rateLimit': 1000,
                'enableRateLimit': True
            }
        }
        
        for exchange_name, config in exchange_configs.items():
            try:
                exchange_class = getattr(ccxt, exchange_name)
                exchange = exchange_class(config)
                self.exchange_connections[exchange_name] = exchange
                logger.info(f"Initialized {exchange_name} connection")
            except (AttributeError, ccxt.NetworkError) as e:
                logger.error(f"Failed to initialize {exchange_name}: {e}")
    
    def _generate_cache_key(self, request: MarketDataRequest) -> str:
        """Generate unique cache key for data request"""
        key_data = {
            'symbol': request.symbol,
            'timeframe': request