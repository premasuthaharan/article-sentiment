# Installation Guide - Market Sentiment Analyzer

## Phase 1 Setup Instructions

### 1. Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (for version control)
- Internet connection (for web scraping and package downloads)

### 2. Environment Setup

```bash
# Navigate to project directory
cd /Users/prema/coding/article-sentiment/article-sentiment

# Create virtual environment (recommended)
python -m venv .venv

# Activate virtual environment
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate     # On Windows

# Upgrade pip
pip install --upgrade pip
```

### 3. Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

### 4. Download NLTK Data

```bash
# Download required NLTK datasets
python -c "
import nltk
nltk.download('punkt')
nltk.download('stopwords') 
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
print('NLTK data downloaded successfully!')
"
```

### 5. Verify Installation

```python
# Test basic imports
python -c "
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import nltk
print('✅ All core libraries imported successfully!')
"
```

### 6. Run the Demo Notebook

```bash
# Start Jupyter
jupyter notebook

# Open the notebook
# Navigate to: notebooks/01_data_acquisition_and_preprocessing.ipynb
```

### 7. Test Individual Components

#### Test Data Collector
```python
from src.data_collector import FinancialNewsCollector

collector = FinancialNewsCollector()
print("✅ Data collector imported successfully!")
```

#### Test Text Preprocessor
```python
from src.text_preprocessor import TextPreprocessor

preprocessor = TextPreprocessor()
test_text = "The S&P 500 rose 2.5% today on strong earnings reports."
processed = preprocessor.preprocess_text(test_text)
print(f"Original: {test_text}")
print(f"Processed: {processed}")
print("✅ Text preprocessor working correctly!")
```

## Common Issues & Solutions

### Issue 1: Import Errors
```bash
# If you get import errors, make sure you're in the right directory
cd /Users/prema/coding/article-sentiment/article-sentiment
python -c "import sys; print(sys.path)"
```

### Issue 2: NLTK Download Errors
```python
# Manual NLTK data download
import nltk
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

### Issue 3: Web Scraping Blocked
If Reuters blocks requests, the sample data will be used automatically. For production use:

1. Add request headers that mimic a real browser
2. Use rotating proxies
3. Implement more sophisticated rate limiting
4. Consider using official APIs when available

### Issue 4: Memory Issues
For large datasets:

```python
# Process data in chunks
chunk_size = 1000
for chunk in pd.read_csv('large_file.csv', chunksize=chunk_size):
    processed_chunk = preprocessor.preprocess_dataframe(chunk)
    # Process chunk
```

## Next Steps After Installation

1. **Run the Complete Notebook**: Execute all cells in `01_data_acquisition_and_preprocessing.ipynb`

2. **Explore the Sample Data**: Check the generated CSV files in the `data/` directory

3. **Customize the Pipeline**: Modify preprocessing parameters in `TextPreprocessor`

4. **Add New Data Sources**: Extend `FinancialNewsCollector` with additional news sites

5. **Prepare for Phase 2**: Review the sentiment analysis requirements and FinBERT documentation

## Performance Optimization

### For Production Use:

```python
# Use multiprocessing for large datasets
from multiprocessing import Pool
import multiprocessing as mp

def process_text_batch(texts):
    preprocessor = TextPreprocessor()
    return [preprocessor.preprocess_text(text) for text in texts]

# Parallel processing
with Pool(mp.cpu_count()) as pool:
    results = pool.map(process_text_batch, text_batches)
```

### Memory Efficient Processing:

```python
# Generator-based processing for large files
def process_headlines_generator(filename):
    preprocessor = TextPreprocessor()
    
    for chunk in pd.read_csv(filename, chunksize=1000):
        processed_chunk = preprocessor.preprocess_dataframe(chunk)
        yield processed_chunk
```

## Troubleshooting Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment activated
- [ ] All requirements installed
- [ ] NLTK data downloaded
- [ ] Correct working directory
- [ ] Internet connection available
- [ ] Sufficient disk space for data files

## Getting Help

1. Check the project README.md for detailed documentation
2. Review the Jupyter notebook for usage examples
3. Examine the source code comments for implementation details
4. Open an issue for bugs or feature requests

---

**Installation Status**: Ready for Phase 1 Development and Testing! 🚀
