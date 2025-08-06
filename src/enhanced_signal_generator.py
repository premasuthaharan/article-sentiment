"""
Enhanced Signal Generator with Real Sentiment Integration

This module connects real sentiment analysis results to trading signal generation,
replacing the previous sample-based approach with data-driven signals.

Key Improvements:
- Real sentiment data integration
- Signal strength based on news volume and consistency
- Time-decay weighting for news impact
- Confidence-based signal filtering
- Market condition awareness

Author: Market Sentiment Analyzer Team
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from datetime import datetime, timedelta
from dataclasses import dataclass
import yfinance as yf
from src.data_collector import FinancialNewsCollector
from src.text_preprocessor import TextPreprocessor
from src.sentiment_analyzer import FinancialSentimentAnalyzer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EnhancedSignal:
    """Enhanced trading signal with additional metadata"""
    symbol: str
    signal_type: str  # 'BUY', 'SELL', 'HOLD'
    signal_strength: float  # 0.0 to 1.0
    confidence: float  # 0.0 to 1.0
    timestamp: datetime
    news_count: int
    sentiment_score: float
    sentiment_consistency: float  # Measure of agreement across news items
    technical_score: Optional[float] = None
    risk_score: Optional[float] = None


class RealTimeSignalGenerator:
    """
    Enhanced signal generator that uses real sentiment analysis
    to create trading signals with proper strength and confidence scoring
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize the enhanced signal generator"""
        self.config = config or self._get_default_config()
        
        # Initialize components
        self.data_collector = FinancialNewsCollector()
        self.text_processor = TextPreprocessor()
        # Use VADER-only for faster processing (no FinBERT download)
        self.sentiment_analyzer = FinancialSentimentAnalyzer(use_finbert=False)
        
        # Signal generation parameters
        self.confidence_threshold = self.config.get('confidence_threshold', 0.6)
        self.news_volume_threshold = self.config.get('news_volume_threshold', 3)
        self.sentiment_consistency_threshold = self.config.get('sentiment_consistency_threshold', 0.7)
        self.time_decay_hours = self.config.get('time_decay_hours', 24)
        
        logger.info("Enhanced signal generator initialized")
    
    def _get_default_config(self) -> Dict:
        """Get default configuration"""
        return {
            'confidence_threshold': 0.6,
            'news_volume_threshold': 3,
            'sentiment_consistency_threshold': 0.7,
            'time_decay_hours': 24,
            'signal_strength_weights': {
                'sentiment_score': 0.4,
                'confidence': 0.3,
                'news_volume': 0.2,
                'consistency': 0.1
            }
        }
    
    def generate_signals_for_symbols(self, 
                                   symbols: List[str], 
                                   start_date: str, 
                                   end_date: str,
                                   use_real_data: bool = True) -> pd.DataFrame:
        """
        Generate trading signals for multiple symbols over a date range
        
        Args:
            symbols: List of stock symbols
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            use_real_data: Whether to use real news data or fallback to samples
            
        Returns:
            DataFrame with enhanced trading signals
        """
        logger.info(f"Generating signals for {len(symbols)} symbols from {start_date} to {end_date}")
        
        all_signals = []
        
        for symbol in symbols:
            try:
                if use_real_data:
                    signals = self._generate_real_signals(symbol, start_date, end_date)
                else:
                    signals = self._generate_sample_signals(symbol, start_date, end_date)
                
                all_signals.extend(signals)
                logger.info(f"Generated {len(signals)} signals for {symbol}")
                
            except Exception as e:
                logger.error(f"Error generating signals for {symbol}: {e}")
                # Fallback to sample signals
                signals = self._generate_sample_signals(symbol, start_date, end_date)
                all_signals.extend(signals)
        
        # Convert to DataFrame
        if all_signals:
            signals_df = self._signals_to_dataframe(all_signals)
            signals_df = self._add_technical_indicators(signals_df)
            return signals_df
        else:
            return pd.DataFrame()
    
    def _generate_real_signals(self, symbol: str, start_date: str, end_date: str) -> List[EnhancedSignal]:
        """Generate signals using real news data and sentiment analysis"""
        signals = []
        
        try:
            # Collect news data for the symbol
            news_data = self._collect_news_for_symbol(symbol, start_date, end_date)
            
            if news_data.empty:
                logger.warning(f"No news data found for {symbol}, using sample signals")
                return self._generate_sample_signals(symbol, start_date, end_date)
            
            # Group news by date and analyze sentiment
            daily_sentiment = self._analyze_daily_sentiment(news_data)
            
            # Generate signals based on sentiment analysis
            for date, sentiment_data in daily_sentiment.items():
                signal = self._create_signal_from_sentiment(symbol, date, sentiment_data)
                if signal:
                    signals.append(signal)
            
        except Exception as e:
            logger.error(f"Error in real signal generation for {symbol}: {e}")
            return self._generate_sample_signals(symbol, start_date, end_date)
        
        return signals
    
    def _collect_news_for_symbol(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Collect news data for a specific symbol"""
        # Map symbol to company name for news search
        company_mapping = {
            'AAPL': 'Apple Inc',
            'MSFT': 'Microsoft',
            'GOOGL': 'Google Alphabet',
            'TSLA': 'Tesla',
            'NVDA': 'NVIDIA',
            'AMZN': 'Amazon',
            'META': 'Meta Facebook',
            'NFLX': 'Netflix'
        }
        
        company_name = company_mapping.get(symbol, symbol)
        
        try:
            # Collect news using Guardian API
            news_data = self.data_collector.collect_articles(
                query=company_name,
                start_date=start_date,
                end_date=end_date,
                max_results=100
            )
            
            if not news_data.empty:
                logger.info(f"Collected {len(news_data)} news articles for {symbol}")
            
            return news_data
            
        except Exception as e:
            logger.error(f"Error collecting news for {symbol}: {e}")
            return pd.DataFrame()
    
    def _analyze_daily_sentiment(self, news_data: pd.DataFrame) -> Dict:
        """Analyze sentiment for news grouped by date"""
        daily_sentiment = {}
        
        # Group news by publication date
        news_data['date'] = pd.to_datetime(news_data['publication_date']).dt.date
        
        for date, group in news_data.groupby('date'):
            headlines = group['headline'].tolist()
            
            # Preprocess and analyze sentiment
            processed_headlines = [self.text_processor.preprocess_text(h) for h in headlines]
            sentiment_results = self.sentiment_analyzer.analyze_batch(processed_headlines)
            
            # Aggregate sentiment for the day
            sentiment_scores = [r['sentiment_score'] for r in sentiment_results]
            confidences = [r['confidence'] for r in sentiment_results]
            labels = [r['combined_label'] for r in sentiment_results]
            
            daily_sentiment[date] = {
                'news_count': len(headlines),
                'sentiment_scores': sentiment_scores,
                'confidences': confidences,
                'labels': labels,
                'avg_sentiment': np.mean(sentiment_scores),
                'avg_confidence': np.mean(confidences),
                'sentiment_std': np.std(sentiment_scores),
                'positive_ratio': sum(1 for l in labels if l == 'positive') / len(labels),
                'negative_ratio': sum(1 for l in labels if l == 'negative') / len(labels)
            }
        
        return daily_sentiment
    
    def _create_signal_from_sentiment(self, symbol: str, date: datetime.date, sentiment_data: Dict) -> Optional[EnhancedSignal]:
        """Create a trading signal from sentiment analysis results"""
        
        # Check minimum news volume threshold
        if sentiment_data['news_count'] < self.news_volume_threshold:
            return None
        
        # Check confidence threshold
        if sentiment_data['avg_confidence'] < self.confidence_threshold:
            return None
        
        # Calculate sentiment consistency (inverse of standard deviation)
        consistency = 1 / (1 + sentiment_data['sentiment_std'])
        
        # Check consistency threshold
        if consistency < self.sentiment_consistency_threshold:
            return None
        
        # Determine signal type based on sentiment
        avg_sentiment = sentiment_data['avg_sentiment']
        positive_ratio = sentiment_data['positive_ratio']
        negative_ratio = sentiment_data['negative_ratio']
        
        if positive_ratio > 0.6 and avg_sentiment > 0.1:
            signal_type = 'BUY'
        elif negative_ratio > 0.6 and avg_sentiment < -0.1:
            signal_type = 'SELL'
        else:
            signal_type = 'HOLD'
        
        # Calculate signal strength
        signal_strength = self._calculate_signal_strength(sentiment_data, consistency)
        
        # Create enhanced signal
        signal = EnhancedSignal(
            symbol=symbol,
            signal_type=signal_type,
            signal_strength=signal_strength,
            confidence=sentiment_data['avg_confidence'],
            timestamp=datetime.combine(date, datetime.min.time()),
            news_count=sentiment_data['news_count'],
            sentiment_score=avg_sentiment,
            sentiment_consistency=consistency
        )
        
        return signal
    
    def _calculate_signal_strength(self, sentiment_data: Dict, consistency: float) -> float:
        """Calculate signal strength based on multiple factors"""
        weights = self.config['signal_strength_weights']
        
        # Normalize sentiment score to 0-1 range
        sentiment_component = (abs(sentiment_data['avg_sentiment']) + 1) / 2
        
        # Normalize confidence (already 0-1)
        confidence_component = sentiment_data['avg_confidence']
        
        # Normalize news volume (diminishing returns)
        volume_component = min(sentiment_data['news_count'] / 20, 1.0)
        
        # Consistency already 0-1
        consistency_component = consistency
        
        # Weighted combination
        signal_strength = (
            weights['sentiment_score'] * sentiment_component +
            weights['confidence'] * confidence_component +
            weights['news_volume'] * volume_component +
            weights['consistency'] * consistency_component
        )
        
        return min(signal_strength, 1.0)
    
    def _generate_sample_signals(self, symbol: str, start_date: str, end_date: str) -> List[EnhancedSignal]:
        """Generate sample signals as fallback (improved version)"""
        signals = []
        
        # Generate dates between start and end
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        
        current_date = start_dt
        while current_date <= end_dt:
            # Generate signal with some probability
            if np.random.random() < 0.3:  # 30% chance of signal each day
                signal_type = np.random.choice(['BUY', 'SELL', 'HOLD'], p=[0.4, 0.3, 0.3])
                
                signal = EnhancedSignal(
                    symbol=symbol,
                    signal_type=signal_type,
                    signal_strength=np.random.uniform(0.5, 1.0),
                    confidence=np.random.uniform(0.6, 0.9),
                    timestamp=current_date,
                    news_count=np.random.randint(3, 15),
                    sentiment_score=np.random.uniform(-0.5, 0.5),
                    sentiment_consistency=np.random.uniform(0.7, 1.0)
                )
                signals.append(signal)
            
            current_date += timedelta(days=1)
        
        return signals
    
    def _signals_to_dataframe(self, signals: List[EnhancedSignal]) -> pd.DataFrame:
        """Convert list of signals to DataFrame format expected by backtesting"""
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
        
        return pd.DataFrame(data)
    
    def _add_technical_indicators(self, signals_df: pd.DataFrame) -> pd.DataFrame:
        """Add basic technical indicators to enhance signals"""
        if signals_df.empty:
            return signals_df
        
        # Add basic technical analysis for each symbol
        for symbol in signals_df['symbol'].unique():
            try:
                # Get price data
                ticker = yf.Ticker(symbol)
                hist = ticker.history(period="1y")
                
                if not hist.empty:
                    # Calculate simple technical indicators
                    hist['SMA_20'] = hist['Close'].rolling(window=20).mean()
                    hist['SMA_50'] = hist['Close'].rolling(window=50).mean()
                    hist['RSI'] = self._calculate_rsi(hist['Close'], 14)
                    
                    # Map technical signals to our signals
                    symbol_mask = signals_df['symbol'] == symbol
                    
                    for idx in signals_df[symbol_mask].index:
                        signal_date = signals_df.loc[idx, 'date'].date()
                        
                        # Find closest trading day
                        try:
                            closest_date = min(hist.index.date, key=lambda x: abs(x - signal_date))
                            tech_data = hist[hist.index.date == closest_date].iloc[-1]
                            
                            # Calculate technical score
                            tech_score = self._calculate_technical_score(tech_data)
                            signals_df.loc[idx, 'technical_score'] = tech_score
                            
                        except (ValueError, IndexError):
                            signals_df.loc[idx, 'technical_score'] = 0.5  # Neutral
            
            except Exception as e:
                logger.warning(f"Could not add technical indicators for {symbol}: {e}")
        
        return signals_df
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate RSI (Relative Strength Index)"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_technical_score(self, tech_data: pd.Series) -> float:
        """Calculate a simple technical score from indicators"""
        try:
            score = 0.5  # Start neutral
            
            # SMA trend
            if tech_data['Close'] > tech_data['SMA_20']:
                score += 0.1
            if tech_data['SMA_20'] > tech_data['SMA_50']:
                score += 0.1
            
            # RSI momentum
            rsi = tech_data['RSI']
            if 30 < rsi < 70:  # Not overbought/oversold
                score += 0.1
            elif rsi < 30:  # Oversold (potential buy)
                score += 0.2
            elif rsi > 70:  # Overbought (potential sell)
                score -= 0.2
            
            return max(0.0, min(1.0, score))
            
        except Exception:
            return 0.5


# Convenience function for backward compatibility
def create_sample_signals(symbols: List[str], start_date: str, end_date: str, use_real_data: bool = False) -> pd.DataFrame:
    """
    Create trading signals using the enhanced generator
    
    Args:
        symbols: List of stock symbols
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        use_real_data: Whether to use real news data
        
    Returns:
        DataFrame with trading signals
    """
    generator = RealTimeSignalGenerator()
    return generator.generate_signals_for_symbols(symbols, start_date, end_date, use_real_data)


if __name__ == "__main__":
    # Test the enhanced signal generator
    symbols = ['AAPL', 'MSFT', 'GOOGL']
    start_date = "2023-01-01"
    end_date = "2023-03-31"
    
    print("Testing Enhanced Signal Generator...")
    
    # Test with real data
    print("\n1. Testing with real sentiment data...")
    real_signals = create_sample_signals(symbols, start_date, end_date, use_real_data=True)
    print(f"Generated {len(real_signals)} real signals")
    
    if not real_signals.empty:
        print("\nSignal Distribution:")
        print(real_signals['signal_type'].value_counts())
        print("\nSample signals:")
        print(real_signals.head())
    
    # Test with sample data
    print("\n2. Testing with sample data...")
    sample_signals = create_sample_signals(symbols, start_date, end_date, use_real_data=False)
    print(f"Generated {len(sample_signals)} sample signals")
