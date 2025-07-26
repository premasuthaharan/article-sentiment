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

## Current Status: Phase 1 Complete ✅

### Implemented Features

- ✅ Project structure and directory organization
- ✅ Comprehensive requirements.txt with all dependencies
- ✅ Financial news data collector (Reuters Markets scraping)
- ✅ Advanced text preprocessing pipeline with NLTK
- ✅ Sample data generation and processing demonstration
- ✅ Jupyter notebook with complete workflow examples

## Project Structure

```
article-sentiment/
├── src/
│   ├── data_collector.py      # Reuters news scraping
│   ├── text_preprocessor.py   # Text cleaning and NLP pipeline
│   ├── sentiment_analyzer.py  # [Phase 2] FinBERT/VADER integration
│   └── signal_generator.py    # [Phase 2] Trading signal generation
├── data/
│   ├── raw/                   # Raw scraped data
│   └── processed/             # Cleaned and processed data
├── models/                    # Trained models and configurations
├── notebooks/
│   ├── 01_data_acquisition_and_preprocessing.ipynb  # Current phase
│   └── 02_sentiment_analysis.ipynb                  # Next phase
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd article-sentiment

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### 2. Run Data Collection

```python
from src.data_collector import FinancialNewsCollector

# Collect headlines from Reuters
collector = FinancialNewsCollector()
headlines = collector.collect_headlines(max_pages=1)
filepath = collector.save_to_csv(headlines)
print(f"Collected {len(headlines)} headlines saved to {filepath}")
```

### 3. Preprocess Text Data

```python
from src.text_preprocessor import TextPreprocessor
import pandas as pd

# Load and preprocess headlines
df = pd.read_csv(filepath)
preprocessor = TextPreprocessor()
processed_df = preprocessor.preprocess_dataframe(df)
processed_filepath = preprocessor.save_processed_data(processed_df)
```

### 4. Explore the Jupyter Notebook

```bash
jupyter notebook notebooks/01_data_acquisition_and_preprocessing.ipynb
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
