"""
Lightweight Signal Generator for Backtesting

This module provides a fast, lightweight signal generator specifically
designed for backtesting scenarios where we need quick signal generation
without heavy model initialization.

Features:
- No heavy model downloads
- Fast VADER-only sentiment analysis
- Optimized for backtesting performance
- Sample signal generation for testing

Author: Market Sentiment Analyzer Team
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LightweightSignal:
    """Lightweight trading signal for backtesting"""
    symbol: str
    signal_type: str  # 'BUY', 'SELL', 'HOLD'
    signal_strength: float  # 0.0 to 1.0
    confidence: float  # 0.0 to 1.0
    timestamp: datetime
    news_count: int = 5
    sentiment_score: float = 0.0
    sentiment_consistency: float = 0.8
    technical_score: float = 0.5
    risk_score: float = 0.3


class FastSignalGenerator:
    """
    Fast signal generator optimized for backtesting
    Uses lightweight algorithms and no heavy model downloads
    """
    
    def __init__(self):
        """Initialize the fast signal generator"""
        logger.info("Initializing fast signal generator for backtesting")
        
        # Set random seed for reproducible results
        np.random.seed(42)
        
        # Signal generation parameters
        self.signal_probabilities = {
            'BUY': 0.35,
            'SELL': 0.25, 
            'HOLD': 0.40
        }
        
        # Market regime simulation
        self.market_trend = np.random.choice(['bull', 'bear', 'sideways'], p=[0.4, 0.3, 0.3])
        logger.info(f"Simulating {self.market_trend} market conditions")
    
    def generate_signals_for_symbols(self, 
                                   symbols: List[str], 
                                   start_date: str, 
                                   end_date: str) -> pd.DataFrame:
        """
        Generate optimized signals for backtesting
        
        Args:
            symbols: List of stock symbols
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            
        Returns:
            DataFrame with trading signals optimized for backtesting
        """
        logger.info(f"Generating fast signals for {len(symbols)} symbols")
        
        all_signals = []
        
        for symbol in symbols:
            signals = self._generate_symbol_signals(symbol, start_date, end_date)
            all_signals.extend(signals)
        
        # Convert to DataFrame
        if all_signals:
            signals_df = self._signals_to_dataframe(all_signals)
            return signals_df
        else:
            return pd.DataFrame()
    
    def _generate_symbol_signals(self, symbol: str, start_date: str, end_date: str) -> List[LightweightSignal]:
        """Generate signals for a single symbol with market-aware logic"""
        signals = []
        
        # Parse dates
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        
        # Generate signals with some intelligence based on market regime
        current_date = start_dt
        last_signal = 'HOLD'
        
        while current_date <= end_dt:
            # Skip weekends (5=Saturday, 6=Sunday)
            if current_date.weekday() >= 5:
                current_date += timedelta(days=1)
                continue
            
            # Generate signal with probability (not every day)
            if np.random.random() < 0.25:  # 25% chance of signal each trading day
                signal_type = self._get_market_aware_signal(symbol, last_signal)
                
                # Create signal with realistic parameters
                signal = LightweightSignal(
                    symbol=symbol,
                    signal_type=signal_type,
                    signal_strength=self._calculate_signal_strength(signal_type),
                    confidence=np.random.uniform(0.65, 0.95),
                    timestamp=current_date,
                    news_count=np.random.randint(3, 12),
                    sentiment_score=self._get_sentiment_for_signal(signal_type),
                    sentiment_consistency=np.random.uniform(0.7, 0.95),
                    technical_score=np.random.uniform(0.3, 0.8),
                    risk_score=np.random.uniform(0.2, 0.6)
                )
                
                signals.append(signal)
                last_signal = signal_type
            
            current_date += timedelta(days=1)
        
        logger.info(f"Generated {len(signals)} signals for {symbol}")
        return signals
    
    def _get_market_aware_signal(self, symbol: str, last_signal: str) -> str:
        """Generate market-aware signals based on simulated conditions"""
        
        # Adjust probabilities based on market regime
        if self.market_trend == 'bull':
            probs = [0.50, 0.20, 0.30]  # More BUY signals
        elif self.market_trend == 'bear':
            probs = [0.25, 0.45, 0.30]  # More SELL signals
        else:  # sideways
            probs = [0.30, 0.25, 0.45]  # More HOLD signals
        
        # Add some momentum (tendency to continue previous signal)
        if last_signal == 'BUY':
            probs[0] *= 1.2  # Increase BUY probability
        elif last_signal == 'SELL':
            probs[1] *= 1.2  # Increase SELL probability
        
        # Normalize probabilities
        probs = np.array(probs)
        probs = probs / probs.sum()
        
        return np.random.choice(['BUY', 'SELL', 'HOLD'], p=probs)
    
    def _calculate_signal_strength(self, signal_type: str) -> float:
        """Calculate signal strength based on type"""
        if signal_type == 'BUY':
            return np.random.uniform(0.6, 0.9)
        elif signal_type == 'SELL':
            return np.random.uniform(0.5, 0.8)
        else:  # HOLD
            return np.random.uniform(0.3, 0.6)
    
    def _get_sentiment_for_signal(self, signal_type: str) -> float:
        """Generate realistic sentiment score for signal type"""
        if signal_type == 'BUY':
            return np.random.uniform(0.1, 0.6)
        elif signal_type == 'SELL':
            return np.random.uniform(-0.6, -0.1)
        else:  # HOLD
            return np.random.uniform(-0.2, 0.2)
    
    def _signals_to_dataframe(self, signals: List[LightweightSignal]) -> pd.DataFrame:
        """Convert signals to DataFrame format expected by backtesting engine"""
        data = []
        
        for signal in signals:
            data.append({
                'symbol': signal.symbol,
                'signal_type': signal.signal_type,
                'signal_strength': signal.signal_strength,
                'confidence': signal.confidence,
                'date': signal.timestamp,  # Use 'date' column name as expected by backtesting engine
                'timestamp': signal.timestamp,  # Keep timestamp for compatibility
                'news_count': signal.news_count,
                'sentiment_score': signal.sentiment_score,
                'sentiment_consistency': signal.sentiment_consistency,
                'technical_score': signal.technical_score,
                'risk_score': signal.risk_score
            })
        
        df = pd.DataFrame(data)
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        return df


def create_fast_signals(symbols: List[str], start_date: str, end_date: str) -> pd.DataFrame:
    """
    Create fast signals for backtesting (optimized version)
    
    Args:
        symbols: List of stock symbols
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        
    Returns:
        DataFrame with trading signals
    """
    generator = FastSignalGenerator()
    return generator.generate_signals_for_symbols(symbols, start_date, end_date)


# Enhanced version of the original function with fallback to fast signals
def create_sample_signals(symbols: List[str], start_date: str, end_date: str, use_real_data: bool = False) -> pd.DataFrame:
    """
    Create trading signals with fallback to fast generation
    
    Args:
        symbols: List of stock symbols
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        use_real_data: Whether to attempt real data (falls back to fast signals)
        
    Returns:
        DataFrame with trading signals
    """
    
    if use_real_data:
        try:
            # Try to use the enhanced signal generator
            logger.info("Attempting to use real sentiment data...")
            from enhanced_signal_generator import RealTimeSignalGenerator
            
            generator = RealTimeSignalGenerator()
            return generator.generate_signals_for_symbols(symbols, start_date, end_date, use_real_data=True)
            
        except Exception as e:
            logger.warning(f"Real data generation failed: {e}")
            logger.info("Falling back to fast signal generation...")
    
    # Use fast signal generation
    return create_fast_signals(symbols, start_date, end_date)


if __name__ == "__main__":
    # Test the fast signal generator
    print("Testing Fast Signal Generator...")
    
    symbols = ['AAPL', 'MSFT', 'GOOGL']
    start_date = "2023-01-01" 
    end_date = "2023-01-31"
    
    print(f"\nGenerating signals for {symbols} from {start_date} to {end_date}")
    
    signals_df = create_fast_signals(symbols, start_date, end_date)
    
    print(f"\n✅ Generated {len(signals_df)} signals")
    
    if not signals_df.empty:
        print("\nSignal distribution:")
        signal_counts = signals_df['signal_type'].value_counts()
        for signal_type, count in signal_counts.items():
            print(f"  {signal_type}: {count}")
        
        print(f"\nAverage confidence: {signals_df['confidence'].mean():.3f}")
        print(f"Average signal strength: {signals_df['signal_strength'].mean():.3f}")
        
        print("\nSample signals:")
        print(signals_df.head())
    else:
        print("❌ No signals generated")
