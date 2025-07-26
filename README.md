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

## Current Status: Phase 2 Complete ✅

### Phase 1: Data Collection & Preprocessing ✅
- ✅ Guardian API integration for ethical news collection
- ✅ Advanced text preprocessing pipeline with NLTK
- ✅ Secure API key management with .env configuration
- ✅ Comprehensive data validation and cleaning

### Phase 2: Sentiment Analysis & Trading Signals ✅
- ✅ **FinBERT Integration**: Financial domain-specific BERT model
- ✅ **VADER Integration**: Fast lexicon-based sentiment analysis
- ✅ **Combined Scoring**: Weighted ensemble for robust predictions
- ✅ **Trading Signal Generation**: Multi-factor signal algorithm
- ✅ **Risk Assessment**: Automated risk level classification
- ✅ **Portfolio Management**: Signal aggregation and ranking
- ✅ **Batch Processing**: Efficient analysis of large datasets

### Phase 3: Backtesting & Dashboard (Next)
- 🔄 Historical performance backtesting framework
- 🔄 Interactive Streamlit dashboard
- 🔄 Real-time monitoring and alerts
- 🔄 Advanced analytics and optimization

## Project Structure

```
article-sentiment/
├── src/
│   ├── data_collector.py         # Guardian API news collection
│   ├── text_preprocessor.py      # Text cleaning and NLP pipeline
│   ├── sentiment_analyzer.py     # ✅ FinBERT/VADER sentiment analysis
│   └── signal_generator.py       # ✅ Trading signal generation
├── data/
│   ├── raw/                      # Raw news data from Guardian API
│   ├── processed/                # Sentiment analysis results
│   └── signals/                  # Generated trading signals
├── models/                       # Trained models and configurations
├── notebooks/
│   ├── 01_data_acquisition_and_preprocessing.ipynb  # Phase 1
│   ├── 02_sentiment_analysis_and_signals.ipynb     # ✅ Phase 2
│   └── 03_backtesting_and_dashboard.ipynb          # Phase 3 (next)
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variables template
├── .gitignore                    # Git ignore rules (excludes .env)
├── GUARDIAN_API_SETUP.md         # Guardian API setup guide
├── SECURITY.md                   # Security best practices
└── README.md                     # This file
```

## 🚀 Key Features

### 📰 Data Collection
- **Guardian API Integration**: Ethical, legal access to high-quality financial news
- **Multi-section Support**: Business, economics, money sections
- **Rich Metadata**: Publication dates, sections, tags, and more
- **Rate Limiting**: Respectful API usage with configurable delays
- **Error Handling**: Robust data collection with retry mechanisms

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

### 🔒 Security & Best Practices
- **Environment Variables**: Secure API key management with .env files
- **Git Security**: Comprehensive .gitignore to prevent secret leaks
- **Documentation**: Detailed setup guides and security practices
- **Error Handling**: Graceful failures and informative logging

## Quick Start

### 1. Setup Environment

```bash
# Clone the repository
git clone <repository-url>
cd article-sentiment

# Install dependencies
pip install -r requirements.txt

# Setup environment variables
cp .env.example .env
# Edit .env and add your Guardian API key (see GUARDIAN_API_SETUP.md)
```

### 2. Guardian API Setup

1. Get your free Guardian API key: [Guardian Open Platform](https://open-platform.theguardian.com/access/)
2. Add it to your `.env` file:
   ```bash
   GUARDIAN_API_KEY=your-api-key-here
   ```

### 3. Run Complete Analysis

```python
# Complete pipeline example
from src.data_collector import FinancialNewsCollector
from src.sentiment_analyzer import FinancialSentimentAnalyzer
from src.signal_generator import TradingSignalGenerator

# 1. Collect financial news
collector = FinancialNewsCollector()
headlines = collector.collect_headlines(
    sections=['business', 'economics'], 
    days_back=7
)

# 2. Analyze sentiment
analyzer = FinancialSentimentAnalyzer()
sentiment_df = analyzer.analyze_dataframe(headlines, text_column='headline')

# 3. Generate trading signals
signal_generator = TradingSignalGenerator()
market_signal = signal_generator.generate_signal(sentiment_df, symbol="MARKET")

print(f"Market Signal: {market_signal.signal_type.value}")
print(f"Confidence: {market_signal.confidence:.3f}")
print(f"Risk Level: {market_signal.risk_level.value}")
```

### 4. Explore Jupyter Notebooks

```bash
# Phase 1: Data collection and preprocessing
jupyter notebook notebooks/01_data_acquisition_and_preprocessing.ipynb

# Phase 2: Sentiment analysis and trading signals (NEW!)
jupyter notebook notebooks/02_sentiment_analysis_and_signals.ipynb
```

## Key Components

### Data Collector (`src/data_collector.py`)

- **Source**: Reuters Markets section
- **Features**: Error handling, rate limiting, multiple selector strategies
- **Output**: CSV files with headlines, URLs, timestamps, and metadata
- **Extensible**: Easy to add new news sources

### Text Preprocessor (`src/text_preprocessor.py`)

- **Cleaning**: Lowercase, URL removal, whitespace normalization
- **Tokenization**: NLTK word tokenization
- **Stop Words**: English + financial-specific stop words
- **Preprocessing**: Punctuation handling, number processing
- **Stemming/Lemmatization**: Configurable word normalization
- **Financial Focus**: Preserves $ and % symbols, financial terminology

### Sample Data

The project includes sample Reuters headlines for testing:

- Stock market movements and Fed policy
- Tech earnings and cryptocurrency news
- Oil prices and currency fluctuations
- Economic indicators and central bank policies

## Dependencies

### Core Libraries
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **requests**: HTTP requests for web scraping
- **beautifulsoup4**: HTML parsing
- **nltk**: Natural language processing

### Future Phases
- **transformers**: FinBERT model integration
- **torch**: PyTorch for deep learning
- **yfinance**: Stock price data
- **streamlit**: Interactive web dashboard

## Next Steps (Phase 2)

1. **Sentiment Analysis Implementation**
   - Integrate FinBERT for advanced financial sentiment
   - Add VADER for baseline sentiment scoring
   - Create sentiment pipeline with confidence scores

2. **Signal Generation**
   - Convert sentiment scores to trading signals
   - Implement signal filtering and risk management
   - Add position sizing algorithms

3. **Backtesting Framework**
   - Historical stock data integration
   - Portfolio simulation engine
   - Performance metrics and visualization

## Usage Examples

### Basic Workflow

```python
# 1. Collect news data
from src.data_collector import FinancialNewsCollector
collector = FinancialNewsCollector()
headlines = collector.collect_headlines()

# 2. Preprocess text
from src.text_preprocessor import TextPreprocessor
preprocessor = TextPreprocessor()
processed_data = preprocessor.preprocess_dataframe(headlines_df)

# 3. View results
print("Original:", processed_data['headline'].iloc[0])
print("Processed:", processed_data['processed_text'].iloc[0])
```

### Custom Configuration

```python
# Custom text preprocessor
preprocessor = TextPreprocessor(
    use_lemmatization=True,
    use_stemming=False,
    language='english'
)

# Custom data collector
collector = FinancialNewsCollector(
    base_url="https://www.reuters.com/markets/",
    delay=2.0  # Slower scraping for politeness
)
```

## Contributing

This project is structured for easy extension:

1. **Adding News Sources**: Extend `FinancialNewsCollector` with new scraping methods
2. **Custom Preprocessing**: Modify `TextPreprocessor` pipeline steps
3. **New Sentiment Models**: Add model integration in upcoming sentiment analyzer
4. **Signal Strategies**: Implement custom trading logic in signal generator

## License

MIT License - see LICENSE file for details.

## Contact

For questions or collaboration opportunities, please open an issue or contact the project maintainers.

---

**Phase 1 Status**: ✅ Complete - Foundation Ready for Sentiment Analysis
**Next Milestone**: Phase 2 - FinBERT Integration & Signal Generation
