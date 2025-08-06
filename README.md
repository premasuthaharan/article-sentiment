# Market Sentiment Analyzer & Trading Signal Generator

A comprehensive Python-based system for extracting sentiment from financial text data, generating trading signals, and backtesting performance.

## Project Overview

This project implements a complete pipeline for financial sentiment analysis and algorithmic trading signal generation:

1. **Data Collection**: Scrape financial news headlines from Reuters Markets
2. **Text Preprocessing**: Clean and prepare text for NLP analysis
3. **Sentiment Analysis**: Use FinBERT and VADER for sentiment scoring
4. **Signal Generation**: Convert sentiment to buy/sell/hold signals
5. **Backtesting**: Simulate trading performance with historical data
6. **Visualization**: Display trends and results

### Data Collection & Preprocessing
- Guardian API integration
- Advanced text preprocessing pipeline with NLTK
- Secure API key management with .env configuration
- Comprehensive data validation and cleaning

### Sentiment Analysis & Trading Signals 
-  **FinBERT Integration**: Financial domain-specific BERT model
-  **VADER Integration**: Fast lexicon-based sentiment analysis
-  **Combined Scoring**: Weighted ensemble for robust predictions
-  **Trading Signal Generation**: Multi-factor signal algorithm
-  **Risk Assessment**: Automated risk level classification
-  **Portfolio Management**: Signal aggregation and ranking
-  **Batch Processing**: Efficient analysis of large datasets

### Backtesting & Dashboard 
-  **Advanced Backtesting Framework**: Historical performance simulation
-  **Interactive Streamlit Dashboard**: Real-time monitoring interface
-  **Performance Analytics**: Comprehensive risk-adjusted metrics
-  **Production-Ready System**: End-to-end automation
-  **Benchmark Comparison**: Strategy performance vs S&P 500 baseline

## 🚀 Key Features

### 📰 Data Collection
- **Guardian API Integration**: Ethical, legal access to high-quality financial news
- **Multi-section Support**: Business, economics, money sections

### 🧠 Advanced Sentiment Analysis
- **FinBERT Model**: State-of-the-art financial domain BERT model
- **VADER Integration**: Fast, lexicon-based sentiment analysis
- **Ensemble Scoring**: Combined predictions for improved accuracy
- **Confidence Metrics**: Reliability scores for each prediction
- **Batch Processing**: Efficient analysis of large datasets

### 📈 Trading Signal Generation
- **Multi-factor Analysis**: Sentiment, volume, volatility, and confidence
- **Risk Assessment**: Automated risk level classification (LOW → EXTREME)
- **Signal Types**: BUY, SELL, HOLD, STRONG_BUY, STRONG_SELL
- **Portfolio Management**: Signal aggregation and ranking
- **Configurable Rules**: Customizable thresholds and parameters

## Dependencies

### Core Libraries
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **requests**: HTTP requests for web scraping
- **beautifulsoup4**: HTML parsing
- **nltk**: Natural language processing
- **transformers**: FinBERT model integration
- **torch**: PyTorch for deep learning
- **yfinance**: Stock price data
- **streamlit**: Interactive web dashboard

### Dashboard Features
- 📊 **Real-time Analysis**: Live news collection and sentiment scoring
- 🎯 **Trading Signals**: Dynamic buy/sell/hold recommendations  
- 📈 **Backtesting**: Historical performance simulation
- 🔍 **Risk Analytics**: Comprehensive risk assessment
- 📱 **Responsive UI**: Works on desktop and mobile

## 🔄 **Next Steps**

### Advanced Features  
- [ ] **Machine learning optimization** with hyperparameter tuning
- [ ] **Multi-timeframe analysis** (intraday, weekly, monthly)
- [ ] **Portfolio optimization** with Modern Portfolio Theory
- [ ] **Alternative data sources** (satellite imagery, economic indicators)
- [ ] **Real-time alerting** via Slack, Discord, or SMS
