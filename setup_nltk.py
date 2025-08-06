#!/usr/bin/env python3
"""
NLTK Data Setup Script for Market Sentiment Analyzer

This script downloads all required NLTK data components needed for the 
text preprocessing and sentiment analysis pipeline.

Run this script once after installing requirements.txt to ensure all
NLTK resources are available.
"""

import nltk
import sys
import os

def download_nltk_data():
    """Download all required NLTK data packages"""
    
    print("🔧 Setting up NLTK data for Market Sentiment Analyzer...")
    print("=" * 60)
    
    # List of required NLTK packages
    required_packages = [
        'stopwords',          # For removing common words
        'punkt',              # For tokenization
        'wordnet',           # For lemmatization
        'averaged_perceptron_tagger',  # For POS tagging
        'vader_lexicon',     # For VADER sentiment analysis
        'omw-1.4',          # Open Multilingual Wordnet
        'punkt_tab'         # Additional punkt data
    ]
    
    successfully_downloaded = []
    failed_downloads = []
    
    for package in required_packages:
        try:
            print(f"📦 Downloading {package}...", end=" ")
            nltk.download(package, quiet=True)
            print("✅")
            successfully_downloaded.append(package)
        except Exception as e:
            print(f"❌ Failed: {e}")
            failed_downloads.append(package)
    
    print("\n" + "=" * 60)
    print("📊 DOWNLOAD SUMMARY:")
    print(f"✅ Successfully downloaded: {len(successfully_downloaded)} packages")
    
    for package in successfully_downloaded:
        print(f"   ✓ {package}")
    
    if failed_downloads:
        print(f"\n❌ Failed to download: {len(failed_downloads)} packages")
        for package in failed_downloads:
            print(f"   ✗ {package}")
        print("\n⚠️  Some features may not work properly.")
        return False
    else:
        print("\n🎉 All NLTK data successfully downloaded!")
        print("✅ Market Sentiment Analyzer is ready to use!")
        return True

def test_nltk_imports():
    """Test that key NLTK components can be imported"""
    
    print("\n🧪 Testing NLTK imports...")
    
    try:
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize
        from nltk.stem import WordNetLemmatizer
        from nltk.tag import pos_tag
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        
        print("✅ All NLTK imports successful!")
        
        # Test basic functionality
        stop_words = set(stopwords.words('english'))
        print(f"✅ Loaded {len(stop_words)} English stopwords")
        
        tokens = word_tokenize("This is a test sentence.")
        print(f"✅ Tokenization working: {len(tokens)} tokens")
        
        lemmatizer = WordNetLemmatizer()
        lemma = lemmatizer.lemmatize("running", "v")
        print(f"✅ Lemmatization working: 'running' -> '{lemma}'")
        
        analyzer = SentimentIntensityAnalyzer()
        score = analyzer.polarity_scores("This is a positive sentence!")
        print(f"✅ VADER sentiment working: {score['compound']:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Import test failed: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Market Sentiment Analyzer - NLTK Setup")
    print("=" * 60)
    
    # Download NLTK data
    download_success = download_nltk_data()
    
    # Test imports
    if download_success:
        test_success = test_nltk_imports()
        
        if test_success:
            print("\n🎯 SETUP COMPLETE!")
            print("You can now run the dashboard with: streamlit run dashboard.py")
            sys.exit(0)
        else:
            print("\n⚠️  Setup completed but some tests failed.")
            sys.exit(1)
    else:
        print("\n❌ Setup failed. Please check your internet connection and try again.")
        sys.exit(1)
