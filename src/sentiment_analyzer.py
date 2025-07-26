"""
Sentiment Analysis Module for Financial News

This module provides comprehensive sentiment analysis capabilities using:
1. FinBERT - Financial domain-specific BERT model
2. VADER - Lexicon and rule-based sentiment analysis
3. Combined scoring for robust sentiment classification

Author: Market Sentiment Analyzer Team
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from datetime import datetime
import warnings

# Sentiment analysis libraries
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SentimentScore:
    """Data class to hold comprehensive sentiment analysis results"""
    
    # Text being analyzed
    text: str
    
    # VADER scores
    vader_compound: float
    vader_positive: float
    vader_negative: float
    vader_neutral: float
    vader_label: str
    
    # FinBERT scores
    finbert_label: str
    finbert_score: float
    finbert_positive: float
    finbert_negative: float
    finbert_neutral: float
    
    # Combined analysis
    combined_score: float
    combined_label: str
    confidence: float
    
    # Metadata
    timestamp: datetime
    model_version: str


class FinancialSentimentAnalyzer:
    """
    Advanced sentiment analysis specifically designed for financial news and text.
    
    Features:
    - FinBERT: State-of-the-art financial domain BERT model
    - VADER: Fast, lexicon-based sentiment analysis
    - Combined scoring: Weighted combination for robust predictions
    - Batch processing: Efficient analysis of multiple texts
    """
    
    def __init__(self, 
                 use_finbert: bool = True,
                 use_vader: bool = True,
                 finbert_model: str = "ProsusAI/finbert",
                 device: str = "auto"):
        """
        Initialize the sentiment analyzer.
        
        Args:
            use_finbert: Whether to use FinBERT model
            use_vader: Whether to use VADER analyzer
            finbert_model: FinBERT model name/path
            device: Device to run models on ('cpu', 'cuda', 'auto')
        """
        self.use_finbert = use_finbert
        self.use_vader = use_vader
        self.model_version = "v1.0"
        
        # Set device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        logger.info(f"Initializing sentiment analyzer on device: {self.device}")
        
        # Initialize models
        self._init_models(finbert_model)
        
    def _init_models(self, finbert_model: str):
        """Initialize sentiment analysis models"""
        
        # Initialize VADER
        if self.use_vader:
            try:
                self.vader_analyzer = SentimentIntensityAnalyzer()
                logger.info("✅ VADER sentiment analyzer initialized")
            except Exception as e:
                logger.error(f"❌ Failed to initialize VADER: {e}")
                self.use_vader = False
        
        # Initialize FinBERT
        if self.use_finbert:
            try:
                logger.info(f"Loading FinBERT model: {finbert_model}")
                self.finbert_tokenizer = AutoTokenizer.from_pretrained(finbert_model)
                self.finbert_model = AutoModelForSequenceClassification.from_pretrained(finbert_model)
                
                # Create pipeline for easier inference
                self.finbert_pipeline = pipeline(
                    "sentiment-analysis",
                    model=self.finbert_model,
                    tokenizer=self.finbert_tokenizer,
                    device=0 if self.device == "cuda" else -1,
                    return_all_scores=True
                )
                logger.info("✅ FinBERT model initialized successfully")
                
            except Exception as e:
                logger.error(f"❌ Failed to initialize FinBERT: {e}")
                logger.info("💡 Falling back to VADER-only analysis")
                self.use_finbert = False
    
    def analyze_sentiment(self, text: str) -> SentimentScore:
        """
        Perform comprehensive sentiment analysis on a single text.
        
        Args:
            text: Text to analyze
            
        Returns:
            SentimentScore object with detailed analysis
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
            
        # Clean text
        text = text.strip()
        
        # VADER Analysis
        vader_scores = self._analyze_vader(text) if self.use_vader else self._empty_vader()
        
        # FinBERT Analysis
        finbert_scores = self._analyze_finbert(text) if self.use_finbert else self._empty_finbert()
        
        # Combined Analysis
        combined_score, combined_label, confidence = self._combine_scores(vader_scores, finbert_scores)
        
        return SentimentScore(
            text=text,
            vader_compound=vader_scores['compound'],
            vader_positive=vader_scores['pos'],
            vader_negative=vader_scores['neg'],
            vader_neutral=vader_scores['neu'],
            vader_label=vader_scores['label'],
            finbert_label=finbert_scores['label'],
            finbert_score=finbert_scores['score'],
            finbert_positive=finbert_scores['positive'],
            finbert_negative=finbert_scores['negative'],
            finbert_neutral=finbert_scores['neutral'],
            combined_score=combined_score,
            combined_label=combined_label,
            confidence=confidence,
            timestamp=datetime.now(),
            model_version=self.model_version
        )
    
    def analyze_batch(self, texts: List[str], batch_size: int = 16) -> List[SentimentScore]:
        """
        Analyze sentiment for multiple texts efficiently.
        
        Args:
            texts: List of texts to analyze
            batch_size: Batch size for processing
            
        Returns:
            List of SentimentScore objects
        """
        results = []
        
        logger.info(f"Analyzing sentiment for {len(texts)} texts...")
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_results = [self.analyze_sentiment(text) for text in batch]
            results.extend(batch_results)
            
            if (i + batch_size) % (batch_size * 5) == 0:  # Log every 5 batches
                logger.info(f"Processed {min(i + batch_size, len(texts))}/{len(texts)} texts")
        
        logger.info("✅ Batch sentiment analysis completed")
        return results
    
    def analyze_dataframe(self, df: pd.DataFrame, text_column: str = 'headline') -> pd.DataFrame:
        """
        Analyze sentiment for a pandas DataFrame with financial news.
        
        Args:
            df: DataFrame containing text data
            text_column: Name of column containing text to analyze
            
        Returns:
            DataFrame with added sentiment columns
        """
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in DataFrame")
        
        logger.info(f"Analyzing sentiment for {len(df)} rows in DataFrame...")
        
        # Analyze all texts
        texts = df[text_column].fillna('').astype(str).tolist()
        sentiment_results = self.analyze_batch(texts)
        
        # Create result DataFrame
        result_df = df.copy()
        
        # Add sentiment columns
        sentiment_data = {
            'vader_compound': [s.vader_compound for s in sentiment_results],
            'vader_label': [s.vader_label for s in sentiment_results],
            'finbert_label': [s.finbert_label for s in sentiment_results],
            'finbert_score': [s.finbert_score for s in sentiment_results],
            'combined_score': [s.combined_score for s in sentiment_results],
            'combined_label': [s.combined_label for s in sentiment_results],
            'confidence': [s.confidence for s in sentiment_results],
            'sentiment_timestamp': [s.timestamp for s in sentiment_results]
        }
        
        for col, values in sentiment_data.items():
            result_df[col] = values
        
        logger.info("✅ DataFrame sentiment analysis completed")
        return result_df
    
    def _analyze_vader(self, text: str) -> Dict:
        """Analyze sentiment using VADER"""
        scores = self.vader_analyzer.polarity_scores(text)
        
        # Determine label based on compound score
        if scores['compound'] >= 0.05:
            label = 'positive'
        elif scores['compound'] <= -0.05:
            label = 'negative'
        else:
            label = 'neutral'
            
        return {
            'compound': scores['compound'],
            'pos': scores['pos'],
            'neg': scores['neg'],
            'neu': scores['neu'],
            'label': label
        }
    
    def _analyze_finbert(self, text: str) -> Dict:
        """Analyze sentiment using FinBERT"""
        try:
            # Get predictions for all labels
            results = self.finbert_pipeline(text)
            
            # Extract scores for each sentiment
            scores = {result['label'].lower(): result['score'] for result in results}
            
            # Get dominant sentiment
            best_result = max(results, key=lambda x: x['score'])
            
            return {
                'label': best_result['label'].lower(),
                'score': best_result['score'],
                'positive': scores.get('positive', 0.0),
                'negative': scores.get('negative', 0.0),
                'neutral': scores.get('neutral', 0.0)
            }
            
        except Exception as e:
            logger.warning(f"FinBERT analysis failed for text: {text[:50]}... Error: {e}")
            return self._empty_finbert()
    
    def _combine_scores(self, vader_scores: Dict, finbert_scores: Dict) -> Tuple[float, str, float]:
        """
        Combine VADER and FinBERT scores for final sentiment.
        
        Args:
            vader_scores: VADER analysis results
            finbert_scores: FinBERT analysis results
            
        Returns:
            Tuple of (combined_score, combined_label, confidence)
        """
        # Weights for combining models
        vader_weight = 0.3
        finbert_weight = 0.7
        
        # If only one model is available, use it with full weight
        if not self.use_vader:
            finbert_weight = 1.0
            vader_weight = 0.0
        elif not self.use_finbert:
            vader_weight = 1.0
            finbert_weight = 0.0
        
        # Map FinBERT labels to numeric scores
        finbert_numeric = self._finbert_to_numeric(finbert_scores['label'], finbert_scores['score'])
        
        # Combine scores
        combined_score = (vader_weight * vader_scores['compound'] + 
                         finbert_weight * finbert_numeric)
        
        # Determine final label
        if combined_score >= 0.1:
            combined_label = 'positive'
        elif combined_score <= -0.1:
            combined_label = 'negative'
        else:
            combined_label = 'neutral'
        
        # Calculate confidence based on agreement and score magnitude
        confidence = self._calculate_confidence(vader_scores, finbert_scores, combined_score)
        
        return combined_score, combined_label, confidence
    
    def _finbert_to_numeric(self, label: str, score: float) -> float:
        """Convert FinBERT categorical output to numeric score"""
        if label == 'positive':
            return score
        elif label == 'negative':
            return -score
        else:  # neutral
            return 0.0
    
    def _calculate_confidence(self, vader_scores: Dict, finbert_scores: Dict, combined_score: float) -> float:
        """Calculate confidence score based on model agreement and score magnitude"""
        
        # Base confidence from score magnitude
        magnitude_confidence = min(abs(combined_score), 1.0)
        
        # Agreement bonus if both models available
        if self.use_vader and self.use_finbert:
            vader_label = vader_scores['label']
            finbert_label = finbert_scores['label']
            
            # Check if models agree
            agreement_bonus = 0.2 if vader_label == finbert_label else 0.0
        else:
            agreement_bonus = 0.0
        
        # FinBERT confidence (if available)
        finbert_confidence = finbert_scores['score'] if self.use_finbert else 0.5
        
        # Combine confidences
        confidence = (0.4 * magnitude_confidence + 
                     0.4 * finbert_confidence + 
                     0.2 * (1.0 if agreement_bonus > 0 else 0.5))
        
        return min(confidence, 1.0)
    
    def _empty_vader(self) -> Dict:
        """Return empty VADER scores when model not available"""
        return {
            'compound': 0.0,
            'pos': 0.0,
            'neg': 0.0,
            'neu': 1.0,
            'label': 'neutral'
        }
    
    def _empty_finbert(self) -> Dict:
        """Return empty FinBERT scores when model not available"""
        return {
            'label': 'neutral',
            'score': 0.33,
            'positive': 0.33,
            'negative': 0.33,
            'neutral': 0.34
        }
    
    def get_model_info(self) -> Dict:
        """Get information about loaded models"""
        return {
            'vader_enabled': self.use_vader,
            'finbert_enabled': self.use_finbert,
            'device': self.device,
            'model_version': self.model_version,
            'cuda_available': torch.cuda.is_available()
        }


# Utility functions for quick sentiment analysis
def quick_sentiment(text: str) -> str:
    """
    Quick sentiment analysis using VADER only.
    
    Args:
        text: Text to analyze
        
    Returns:
        Sentiment label ('positive', 'negative', 'neutral')
    """
    analyzer = FinancialSentimentAnalyzer(use_finbert=False, use_vader=True)
    result = analyzer.analyze_sentiment(text)
    return result.combined_label


def batch_sentiment(texts: List[str]) -> List[Dict]:
    """
    Quick batch sentiment analysis.
    
    Args:
        texts: List of texts to analyze
        
    Returns:
        List of dictionaries with sentiment results
    """
    analyzer = FinancialSentimentAnalyzer()
    results = analyzer.analyze_batch(texts)
    
    return [
        {
            'text': r.text,
            'sentiment': r.combined_label,
            'score': r.combined_score,
            'confidence': r.confidence
        }
        for r in results
    ]


if __name__ == "__main__":
    # Example usage
    analyzer = FinancialSentimentAnalyzer()
    
    # Test texts
    test_texts = [
        "Apple stock surges to record high after strong earnings report",
        "Market crashes as inflation fears grip investors",
        "Federal Reserve maintains steady interest rates"
    ]
    
    print("🔍 Testing Sentiment Analysis:\n")
    
    for text in test_texts:
        result = analyzer.analyze_sentiment(text)
        print(f"Text: {text}")
        print(f"VADER: {result.vader_label} ({result.vader_compound:.3f})")
        print(f"FinBERT: {result.finbert_label} ({result.finbert_score:.3f})")
        print(f"Combined: {result.combined_label} ({result.combined_score:.3f}) - Confidence: {result.confidence:.3f}")
        print("-" * 80)
