"""
Text Preprocessor for Financial News

Handles cleaning and preprocessing of financial news text data for sentiment analysis.
"""

import pandas as pd
import re
import string
import logging
from typing import List
import os
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer


class TextPreprocessor:
    """Preprocesses financial news text for sentiment analysis."""

    def __init__(self, language: str = 'english', 
                 use_stemming: bool = False,
                 use_lemmatization: bool = True):
        self.language = language
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        # Download required NLTK data
        self._download_nltk_data()

        # Initialize NLTK components
        self.stop_words = set(stopwords.words(language))
        self.stemmer = PorterStemmer() if use_stemming else None
        self.lemmatizer = WordNetLemmatizer() if use_lemmatization else None

        # Add financial-specific stop words
        financial_stop_words = {
            'said', 'says', 'reported', 'according', 'reuters', 'news',
            'today', 'yesterday', 'monday', 'tuesday', 'wednesday', 
            'thursday', 'friday', 'saturday', 'sunday'
        }
        self.stop_words.update(financial_stop_words)

    def _download_nltk_data(self):
        """Download required NLTK datasets."""
        import ssl
        
        # Create unverified HTTPS context for NLTK downloads
        try:
            _create_unverified_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        else:
            ssl._create_default_https_context = _create_unverified_https_context
        
        required_data = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']

        for data in required_data:
            try:
                nltk.data.find(f'tokenizers/{data}')
            except LookupError:
                try:
                    nltk.download(data, quiet=True)
                except Exception:
                    # Download failed, but continue anyway
                    pass

    def clean_text(self, text: str) -> str:
        """Basic text cleaning operations."""
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        return text

    def remove_punctuation(self, text: str, keep_financial_symbols: bool = True) -> str:
        """Remove punctuation from text."""
        if keep_financial_symbols:
            translator = str.maketrans('', '', string.punctuation.replace('$', '').replace('%', ''))
        else:
            translator = str.maketrans('', '', string.punctuation)

        return text.translate(translator)

    def remove_numbers(self, text: str, keep_financial_numbers: bool = True) -> str:
        """Remove or process numbers in text."""
        if keep_financial_numbers:
            # Keep numbers with $ or %
            text = re.sub(r'\b(?<![$%])\d+(?![%$])\b', '', text)
        else:
            text = re.sub(r'\d+', '', text)

        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into individual words."""
        try:
            tokens = word_tokenize(text)
            return tokens
        except Exception as e:
            self.logger.warning(f"Error tokenizing text: {e}")
            return text.split()

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stop words from token list."""
        return [token for token in tokens if token.lower() not in self.stop_words]

    def apply_stemming_lemmatization(self, tokens: List[str]) -> List[str]:
        """Apply stemming or lemmatization to tokens."""
        processed_tokens = []

        for token in tokens:
            if self.use_stemming and self.stemmer:
                token = self.stemmer.stem(token)
            elif self.use_lemmatization and self.lemmatizer:
                token = self.lemmatizer.lemmatize(token)

            processed_tokens.append(token)

        return processed_tokens

    def preprocess_text(self, text: str, 
                       remove_punct: bool = True,
                       remove_nums: bool = False,
                       remove_stops: bool = True,
                       min_token_length: int = 2) -> str:
        """Complete preprocessing pipeline for a single text."""
        # Basic cleaning
        text = self.clean_text(text)

        # Remove punctuation
        if remove_punct:
            text = self.remove_punctuation(text)

        # Remove numbers
        if remove_nums:
            text = self.remove_numbers(text)

        # Tokenize
        tokens = self.tokenize_text(text)

        # Remove stop words
        if remove_stops:
            tokens = self.remove_stopwords(tokens)

        # Apply stemming/lemmatization
        tokens = self.apply_stemming_lemmatization(tokens)

        # Filter by minimum length
        tokens = [token for token in tokens if len(token) >= min_token_length and token.strip()]

        return ' '.join(tokens)

    def preprocess_dataframe(self, df: pd.DataFrame, 
                           text_column: str = 'headline',
                           output_column: str = 'processed_text') -> pd.DataFrame:
        """Preprocess text in a pandas DataFrame."""
        self.logger.info(f"Preprocessing {len(df)} texts...")

        result_df = df.copy()

        result_df[output_column] = result_df[text_column].apply(
            lambda x: self.preprocess_text(x) if pd.notna(x) else ""
        )

        original_avg_length = result_df[text_column].str.len().mean()
        processed_avg_length = result_df[output_column].str.len().mean()

        self.logger.info(f"Average text length: {original_avg_length:.1f} -> {processed_avg_length:.1f}")

        return result_df

    def save_processed_data(self, df: pd.DataFrame, filename: str = None) -> str:
        """Save processed data to CSV file."""
        if filename is None:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"processed_headlines_{timestamp}.csv"

        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
        os.makedirs(data_dir, exist_ok=True)

        filepath = os.path.join(data_dir, filename)
        df.to_csv(filepath, index=False, encoding='utf-8')

        self.logger.info(f"Saved processed data to {filepath}")
        return filepath


def main():
    """Main function to demonstrate text preprocessing."""
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

    try:
        csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv') and 'headlines' in f]

        if not csv_files:
            print("No headline CSV files found. Please run data_collector.py first.")
            return

        latest_file = max(csv_files, key=lambda x: os.path.getctime(os.path.join(data_dir, x)))
        filepath = os.path.join(data_dir, latest_file)

        print(f"Processing file: {latest_file}")

        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} headlines")

        preprocessor = TextPreprocessor()
        processed_df = preprocessor.preprocess_dataframe(df)

        output_file = preprocessor.save_processed_data(processed_df)
        print(f"Processed data saved to: {output_file}")

        print("\nSample comparison (original vs processed):")
        for i in range(min(3, len(processed_df))):
            print(f"\nOriginal: {processed_df.iloc[i]['headline']}")
            print(f"Processed: {processed_df.iloc[i]['processed_text']}")

    except Exception as e:
        print(f"Error in main execution: {e}")


if __name__ == "__main__":
    main()
