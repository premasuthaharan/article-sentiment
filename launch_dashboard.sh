#!/bin/bash

# Market Sentiment Analyzer Dashboard Launcher
# ==============================================

echo "🚀 Market Sentiment Analyzer Dashboard Launcher"
echo "==============================================="

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Please run 'python -m venv .venv' first."
    exit 1
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source .venv/bin/activate

# Check if .env file exists
if [ ! -f ".env" ]; then
    echo "⚠️  No .env file found. Please copy .env.example to .env and add your Guardian API key."
    echo "   Run: cp .env.example .env"
    echo "   Then edit .env with your API key from: https://open-platform.theguardian.com/access/"
    exit 1
fi

# Install/upgrade dependencies
echo "� Checking dependencies..."
pip install -q --upgrade -r requirements.txt

# Setup NLTK data
echo "🔧 Setting up NLTK data..."
python -c "
import ssl
import nltk
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

packages = ['stopwords', 'punkt', 'wordnet', 'averaged_perceptron_tagger', 'vader_lexicon', 'punkt_tab']
for package in packages:
    try:
        nltk.download(package, quiet=True)
    except:
        pass
print('✅ NLTK setup complete')
"

# Launch dashboard
echo "� Launching Streamlit dashboard..."
echo "📊 Dashboard will be available at: http://localhost:8501"
echo ""
echo "🔄 Use Ctrl+C to stop the dashboard"
echo ""

streamlit run dashboard.py

echo ""
echo "👋 Dashboard stopped. Thank you for using Market Sentiment Analyzer!"
