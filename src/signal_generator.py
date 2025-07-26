"""
Trading Signal Generator for Market Sentiment Analysis

This module generates trading signals based on:
1. Sentiment analysis scores
2. Market conditions and volatility
3. News volume and frequency patterns
4. Risk management rules

Author: Market Sentiment Analyzer Team
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SignalType(Enum):
    """Enumeration for different types of trading signals"""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    STRONG_BUY = "STRONG_BUY"
    STRONG_SELL = "STRONG_SELL"


class RiskLevel(Enum):
    """Enumeration for risk levels"""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


@dataclass
class TradingSignal:
    """Data class for trading signal information"""
    
    # Signal details
    signal_type: SignalType
    confidence: float
    strength: float
    risk_level: RiskLevel
    
    # Sentiment data
    sentiment_score: float
    sentiment_label: str
    news_volume: int
    avg_sentiment: float
    sentiment_volatility: float
    
    # Market context
    symbol: Optional[str] = None
    sector: Optional[str] = None
    time_horizon: str = "short"  # short, medium, long
    
    # Metadata
    timestamp: datetime = None
    reasoning: str = ""
    target_price: Optional[float] = None
    stop_loss: Optional[float] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


class TradingSignalGenerator:
    """
    Advanced trading signal generator based on sentiment analysis.
    
    Features:
    - Multi-factor signal generation
    - Risk-adjusted recommendations
    - Configurable thresholds and rules
    - Backtesting compatibility
    """
    
    def __init__(self, 
                 config: Optional[Dict] = None):
        """
        Initialize the trading signal generator.
        
        Args:
            config: Configuration dictionary for signal parameters
        """
        # Default configuration
        self.config = {
            # Sentiment thresholds
            'strong_bullish_threshold': 0.6,
            'bullish_threshold': 0.2,
            'bearish_threshold': -0.2,
            'strong_bearish_threshold': -0.6,
            
            # Volume thresholds (number of articles)
            'high_volume_threshold': 10,
            'low_volume_threshold': 2,
            
            # Confidence thresholds
            'high_confidence_threshold': 0.8,
            'medium_confidence_threshold': 0.6,
            
            # Risk management
            'max_risk_level': RiskLevel.HIGH,
            'min_confidence_for_strong_signals': 0.75,
            
            # Time windows (hours)
            'short_term_window': 24,
            'medium_term_window': 72,
            'long_term_window': 168,
            
            # Volatility thresholds
            'high_volatility_threshold': 0.3,
            'low_volatility_threshold': 0.1,
        }
        
        # Update with custom config
        if config:
            self.config.update(config)
            
        logger.info("📈 Trading Signal Generator initialized")
    
    def generate_signal(self, 
                       sentiment_data: pd.DataFrame,
                       symbol: Optional[str] = None,
                       time_horizon: str = "short") -> TradingSignal:
        """
        Generate a trading signal based on sentiment data.
        
        Args:
            sentiment_data: DataFrame with sentiment analysis results
            symbol: Stock symbol (optional)
            time_horizon: Time horizon for signal ("short", "medium", "long")
            
        Returns:
            TradingSignal object with recommendation
        """
        if sentiment_data.empty:
            return self._create_neutral_signal(symbol, time_horizon, "No sentiment data available")
        
        # Calculate sentiment metrics
        metrics = self._calculate_sentiment_metrics(sentiment_data)
        
        # Generate base signal
        signal_type, confidence, reasoning = self._determine_signal_type(metrics)
        
        # Calculate signal strength
        strength = self._calculate_signal_strength(metrics, confidence)
        
        # Assess risk level
        risk_level = self._assess_risk_level(metrics, signal_type)
        
        # Apply risk management rules
        signal_type, confidence = self._apply_risk_management(
            signal_type, confidence, risk_level, metrics
        )
        
        return TradingSignal(
            signal_type=signal_type,
            confidence=confidence,
            strength=strength,
            risk_level=risk_level,
            sentiment_score=metrics['avg_sentiment'],
            sentiment_label=metrics['dominant_sentiment'],
            news_volume=metrics['news_volume'],
            avg_sentiment=metrics['avg_sentiment'],
            sentiment_volatility=metrics['sentiment_volatility'],
            symbol=symbol,
            time_horizon=time_horizon,
            reasoning=reasoning
        )
    
    def generate_batch_signals(self, 
                              sentiment_data_dict: Dict[str, pd.DataFrame],
                              time_horizon: str = "short") -> Dict[str, TradingSignal]:
        """
        Generate trading signals for multiple symbols.
        
        Args:
            sentiment_data_dict: Dictionary mapping symbols to sentiment DataFrames
            time_horizon: Time horizon for signals
            
        Returns:
            Dictionary mapping symbols to TradingSignal objects
        """
        signals = {}
        
        logger.info(f"Generating signals for {len(sentiment_data_dict)} symbols...")
        
        for symbol, data in sentiment_data_dict.items():
            try:
                signal = self.generate_signal(data, symbol, time_horizon)
                signals[symbol] = signal
                logger.debug(f"Generated {signal.signal_type.value} signal for {symbol}")
            except Exception as e:
                logger.error(f"Failed to generate signal for {symbol}: {e}")
                signals[symbol] = self._create_neutral_signal(
                    symbol, time_horizon, f"Error: {str(e)}"
                )
        
        logger.info("✅ Batch signal generation completed")
        return signals
    
    def create_signals_dataframe(self, 
                                signals: Dict[str, TradingSignal]) -> pd.DataFrame:
        """
        Convert trading signals to a pandas DataFrame.
        
        Args:
            signals: Dictionary of trading signals
            
        Returns:
            DataFrame with signal information
        """
        rows = []
        
        for symbol, signal in signals.items():
            rows.append({
                'symbol': symbol,
                'signal_type': signal.signal_type.value,
                'confidence': signal.confidence,
                'strength': signal.strength,
                'risk_level': signal.risk_level.value,
                'sentiment_score': signal.sentiment_score,
                'sentiment_label': signal.sentiment_label,
                'news_volume': signal.news_volume,
                'sentiment_volatility': signal.sentiment_volatility,
                'time_horizon': signal.time_horizon,
                'timestamp': signal.timestamp,
                'reasoning': signal.reasoning
            })
        
        return pd.DataFrame(rows)
    
    def _calculate_sentiment_metrics(self, df: pd.DataFrame) -> Dict:
        """Calculate key sentiment metrics from DataFrame"""
        
        # Ensure required columns exist
        required_cols = ['combined_score', 'combined_label', 'confidence']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Required column '{col}' not found in sentiment data")
        
        # Basic metrics
        avg_sentiment = df['combined_score'].mean()
        sentiment_volatility = df['combined_score'].std()
        news_volume = len(df)
        avg_confidence = df['confidence'].mean()
        
        # Sentiment distribution
        sentiment_counts = df['combined_label'].value_counts()
        dominant_sentiment = sentiment_counts.index[0] if not sentiment_counts.empty else 'neutral'
        
        # Time-based trends (if timestamp available)
        trend_slope = 0.0
        if 'timestamp' in df.columns or 'sentiment_timestamp' in df.columns:
            ts_col = 'timestamp' if 'timestamp' in df.columns else 'sentiment_timestamp'
            if len(df) > 1:
                # Calculate trend over time
                df_sorted = df.sort_values(ts_col)
                x = np.arange(len(df_sorted))
                y = df_sorted['combined_score'].values
                trend_slope = np.polyfit(x, y, 1)[0] if len(x) > 1 else 0.0
        
        # Recent vs historical sentiment (if enough data)
        recent_sentiment = avg_sentiment
        if len(df) >= 10:
            recent_data = df.tail(len(df) // 3)  # Last third of data
            recent_sentiment = recent_data['combined_score'].mean()
        
        return {
            'avg_sentiment': avg_sentiment,
            'sentiment_volatility': sentiment_volatility or 0.1,  # Avoid zero volatility
            'news_volume': news_volume,
            'avg_confidence': avg_confidence,
            'dominant_sentiment': dominant_sentiment,
            'positive_ratio': (sentiment_counts.get('positive', 0) / news_volume) if news_volume > 0 else 0,
            'negative_ratio': (sentiment_counts.get('negative', 0) / news_volume) if news_volume > 0 else 0,
            'neutral_ratio': (sentiment_counts.get('neutral', 0) / news_volume) if news_volume > 0 else 1,
            'trend_slope': trend_slope,
            'recent_sentiment': recent_sentiment
        }
    
    def _determine_signal_type(self, metrics: Dict) -> Tuple[SignalType, float, str]:
        """Determine the primary signal type based on sentiment metrics"""
        
        avg_sentiment = metrics['avg_sentiment']
        confidence = metrics['avg_confidence']
        news_volume = metrics['news_volume']
        volatility = metrics['sentiment_volatility']
        
        reasoning_parts = []
        
        # Base signal from sentiment score
        if avg_sentiment >= self.config['strong_bullish_threshold']:
            base_signal = SignalType.STRONG_BUY
            reasoning_parts.append(f"Strong positive sentiment ({avg_sentiment:.3f})")
        elif avg_sentiment >= self.config['bullish_threshold']:
            base_signal = SignalType.BUY
            reasoning_parts.append(f"Positive sentiment ({avg_sentiment:.3f})")
        elif avg_sentiment <= self.config['strong_bearish_threshold']:
            base_signal = SignalType.STRONG_SELL
            reasoning_parts.append(f"Strong negative sentiment ({avg_sentiment:.3f})")
        elif avg_sentiment <= self.config['bearish_threshold']:
            base_signal = SignalType.SELL
            reasoning_parts.append(f"Negative sentiment ({avg_sentiment:.3f})")
        else:
            base_signal = SignalType.HOLD
            reasoning_parts.append(f"Neutral sentiment ({avg_sentiment:.3f})")
        
        # Adjust based on volume
        if news_volume >= self.config['high_volume_threshold']:
            reasoning_parts.append(f"High news volume ({news_volume} articles)")
            confidence *= 1.1  # Boost confidence with high volume
        elif news_volume < self.config['low_volume_threshold']:
            reasoning_parts.append(f"Low news volume ({news_volume} articles)")
            confidence *= 0.8  # Reduce confidence with low volume
        
        # Adjust based on volatility
        if volatility > self.config['high_volatility_threshold']:
            reasoning_parts.append(f"High sentiment volatility ({volatility:.3f})")
            # High volatility might indicate uncertainty
            if base_signal in [SignalType.STRONG_BUY, SignalType.STRONG_SELL]:
                base_signal = SignalType.BUY if base_signal == SignalType.STRONG_BUY else SignalType.SELL
            confidence *= 0.9
        
        # Cap confidence
        confidence = min(confidence, 1.0)
        
        reasoning = "; ".join(reasoning_parts)
        
        return base_signal, confidence, reasoning
    
    def _calculate_signal_strength(self, metrics: Dict, confidence: float) -> float:
        """Calculate signal strength (0-1) based on multiple factors"""
        
        # Base strength from absolute sentiment score
        sentiment_strength = min(abs(metrics['avg_sentiment']), 1.0)
        
        # Volume factor (normalized)
        volume_factor = min(metrics['news_volume'] / self.config['high_volume_threshold'], 1.0)
        
        # Confidence factor
        confidence_factor = confidence
        
        # Consistency factor (inverse of volatility)
        consistency_factor = max(0.1, 1.0 - metrics['sentiment_volatility'])
        
        # Weighted combination
        strength = (
            0.4 * sentiment_strength +
            0.2 * volume_factor +
            0.2 * confidence_factor +
            0.2 * consistency_factor
        )
        
        return min(strength, 1.0)
    
    def _assess_risk_level(self, metrics: Dict, signal_type: SignalType) -> RiskLevel:
        """Assess risk level based on sentiment characteristics"""
        
        risk_score = 0
        
        # High volatility increases risk
        if metrics['sentiment_volatility'] > self.config['high_volatility_threshold']:
            risk_score += 2
        elif metrics['sentiment_volatility'] > self.config['low_volatility_threshold']:
            risk_score += 1
        
        # Low confidence increases risk
        if metrics['avg_confidence'] < self.config['medium_confidence_threshold']:
            risk_score += 1
        if metrics['avg_confidence'] < 0.4:
            risk_score += 1
        
        # Low volume increases risk
        if metrics['news_volume'] < self.config['low_volume_threshold']:
            risk_score += 1
        
        # Strong signals without strong confidence are risky
        if signal_type in [SignalType.STRONG_BUY, SignalType.STRONG_SELL]:
            if metrics['avg_confidence'] < self.config['min_confidence_for_strong_signals']:
                risk_score += 2
        
        # Map risk score to risk level
        if risk_score >= 5:
            return RiskLevel.EXTREME
        elif risk_score >= 3:
            return RiskLevel.HIGH
        elif risk_score >= 1:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW
    
    def _apply_risk_management(self, 
                              signal_type: SignalType, 
                              confidence: float, 
                              risk_level: RiskLevel, 
                              metrics: Dict) -> Tuple[SignalType, float]:
        """Apply risk management rules to modify signals"""
        
        # Downgrade strong signals if risk is too high
        if risk_level == RiskLevel.EXTREME:
            if signal_type == SignalType.STRONG_BUY:
                signal_type = SignalType.HOLD
                confidence *= 0.5
            elif signal_type == SignalType.STRONG_SELL:
                signal_type = SignalType.HOLD
                confidence *= 0.5
            elif signal_type in [SignalType.BUY, SignalType.SELL]:
                signal_type = SignalType.HOLD
                confidence *= 0.7
        
        elif risk_level == RiskLevel.HIGH:
            if signal_type == SignalType.STRONG_BUY:
                signal_type = SignalType.BUY
                confidence *= 0.8
            elif signal_type == SignalType.STRONG_SELL:
                signal_type = SignalType.SELL
                confidence *= 0.8
        
        # Ensure minimum confidence for non-HOLD signals
        if signal_type != SignalType.HOLD and confidence < 0.3:
            signal_type = SignalType.HOLD
            confidence = 0.3
        
        return signal_type, confidence
    
    def _create_neutral_signal(self, 
                              symbol: Optional[str], 
                              time_horizon: str, 
                              reason: str) -> TradingSignal:
        """Create a neutral/HOLD signal with given reason"""
        
        return TradingSignal(
            signal_type=SignalType.HOLD,
            confidence=0.3,
            strength=0.0,
            risk_level=RiskLevel.LOW,
            sentiment_score=0.0,
            sentiment_label='neutral',
            news_volume=0,
            avg_sentiment=0.0,
            sentiment_volatility=0.0,
            symbol=symbol,
            time_horizon=time_horizon,
            reasoning=reason
        )
    
    def update_config(self, new_config: Dict):
        """Update configuration parameters"""
        self.config.update(new_config)
        logger.info("Configuration updated")
    
    def get_config(self) -> Dict:
        """Get current configuration"""
        return self.config.copy()


class SignalPortfolio:
    """
    Portfolio-level signal management and aggregation.
    """
    
    def __init__(self):
        self.signals: Dict[str, TradingSignal] = {}
        self.portfolio_metrics: Dict = {}
    
    def add_signals(self, signals: Dict[str, TradingSignal]):
        """Add multiple signals to the portfolio"""
        self.signals.update(signals)
        self._calculate_portfolio_metrics()
    
    def add_signal(self, symbol: str, signal: TradingSignal):
        """Add a single signal to the portfolio"""
        self.signals[symbol] = signal
        self._calculate_portfolio_metrics()
    
    def get_top_signals(self, 
                       signal_type: SignalType, 
                       top_n: int = 5) -> List[Tuple[str, TradingSignal]]:
        """Get top N signals of a specific type by confidence"""
        
        filtered_signals = [
            (symbol, signal) for symbol, signal in self.signals.items()
            if signal.signal_type == signal_type
        ]
        
        # Sort by confidence descending
        sorted_signals = sorted(
            filtered_signals, 
            key=lambda x: x[1].confidence, 
            reverse=True
        )
        
        return sorted_signals[:top_n]
    
    def get_portfolio_summary(self) -> Dict:
        """Get summary statistics for the entire portfolio"""
        return self.portfolio_metrics
    
    def _calculate_portfolio_metrics(self):
        """Calculate portfolio-level metrics"""
        if not self.signals:
            self.portfolio_metrics = {}
            return
        
        signals_list = list(self.signals.values())
        
        # Signal distribution
        signal_counts = {}
        for signal in signals_list:
            signal_type = signal.signal_type.value
            signal_counts[signal_type] = signal_counts.get(signal_type, 0) + 1
        
        # Average metrics
        avg_confidence = np.mean([s.confidence for s in signals_list])
        avg_strength = np.mean([s.strength for s in signals_list])
        avg_sentiment = np.mean([s.sentiment_score for s in signals_list])
        
        # Risk distribution
        risk_counts = {}
        for signal in signals_list:
            risk_level = signal.risk_level.value
            risk_counts[risk_level] = risk_counts.get(risk_level, 0) + 1
        
        self.portfolio_metrics = {
            'total_signals': len(signals_list),
            'signal_distribution': signal_counts,
            'risk_distribution': risk_counts,
            'avg_confidence': avg_confidence,
            'avg_strength': avg_strength,
            'avg_sentiment': avg_sentiment,
            'last_updated': datetime.now()
        }


if __name__ == "__main__":
    # Example usage
    
    # Create sample sentiment data
    sample_data = pd.DataFrame({
        'combined_score': [0.7, 0.5, 0.8, 0.6, 0.3],
        'combined_label': ['positive', 'positive', 'positive', 'positive', 'neutral'],
        'confidence': [0.9, 0.8, 0.95, 0.85, 0.7],
        'timestamp': pd.date_range('2024-01-01', periods=5, freq='H')
    })
    
    # Initialize signal generator
    generator = TradingSignalGenerator()
    
    # Generate signal
    signal = generator.generate_signal(sample_data, symbol="AAPL")
    
    print("📈 Trading Signal Example:")
    print(f"Symbol: {signal.symbol}")
    print(f"Signal: {signal.signal_type.value}")
    print(f"Confidence: {signal.confidence:.3f}")
    print(f"Strength: {signal.strength:.3f}")
    print(f"Risk Level: {signal.risk_level.value}")
    print(f"Reasoning: {signal.reasoning}")
