"""
Market Sentiment Analyzer & Trading Signal Generator

A comprehensive Python package for financial sentiment analysis and trading signal generation.

Modules:
- data_collector: Financial news data collection from Reuters
- text_preprocessor: Text cleaning and NLP preprocessing pipeline
- sentiment_analyzer: [Phase 2] FinBERT and VADER sentiment analysis
- signal_generator: [Phase 2] Trading signal generation and backtesting
"""

__version__ = "0.1.0"
__author__ = "Market Sentiment Analyzer Team"
__description__ = "Financial sentiment analysis and trading signal generation system"

# Phase 1 imports (available)
from .data_collector import FinancialNewsCollector
from .text_preprocessor import TextPreprocessor

# Phase 2 imports (coming soon)
# from .sentiment_analyzer import SentimentAnalyzer
# from .signal_generator import SignalGenerator

__all__ = [
    'FinancialNewsCollector',
    'TextPreprocessor',
    # Future Phase 2 exports
    # 'SentimentAnalyzer',
    # 'SignalGenerator'
]
