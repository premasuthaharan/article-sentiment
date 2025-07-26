"""
Financial News Data Collector

This module scrapes financial news headlines from Reuters Markets section.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import logging
from datetime import datetime
from urllib.parse import urljoin
import os
from typing import List, Dict, Optional


class FinancialNewsCollector:
    """Collects financial news headlines from Reuters Markets section."""

    def __init__(self, base_url: str = "https://www.reuters.com/markets/", 
                 delay: float = 1.0):
        self.base_url = base_url
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def fetch_page_content(self, url: str) -> Optional[BeautifulSoup]:
        """Fetch and parse HTML content from a URL."""
        try:
            self.logger.info(f"Fetching content from: {url}")
            response = self.session.get(url, timeout=10)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')
            return soup

        except requests.exceptions.RequestException as e:
            self.logger.error(f"Error fetching {url}: {e}")
            return None

    def extract_headlines(self, soup: BeautifulSoup) -> List[Dict[str, str]]:
        """Extract headlines and metadata from parsed HTML."""
        headlines = []

        # Multiple selectors for Reuters headlines
        headline_selectors = [
            'a[data-testid="Heading"]',
            'h3[data-testid="Heading"] a',
            '.story-title a',
            'h2 a',
            'h3 a'
        ]

        for selector in headline_selectors:
            elements = soup.select(selector)
            if elements:
                self.logger.info(f"Found {len(elements)} headlines using: {selector}")
                break

        for element in elements:
            try:
                headline_text = element.get_text(strip=True)
                if not headline_text:
                    continue

                href = element.get('href', '')
                if href.startswith('/'):
                    full_url = urljoin(self.base_url, href)
                else:
                    full_url = href

                headlines.append({
                    'headline': headline_text,
                    'url': full_url,
                    'scraped_at': datetime.now().isoformat(),
                    'source': 'reuters_markets'
                })

            except Exception as e:
                self.logger.warning(f"Error extracting headline: {e}")
                continue

        return headlines

    def collect_headlines(self, max_pages: int = 1) -> List[Dict[str, str]]:
        """Collect headlines from Reuters Markets section."""
        all_headlines = []

        for page in range(max_pages):
            url = self.base_url if page == 0 else f"{self.base_url}?page={page + 1}"

            soup = self.fetch_page_content(url)
            if soup is None:
                continue

            headlines = self.extract_headlines(soup)
            all_headlines.extend(headlines)

            self.logger.info(f"Collected {len(headlines)} headlines from page {page + 1}")

            if page < max_pages - 1:
                time.sleep(self.delay)

        return all_headlines

    def save_to_csv(self, headlines: List[Dict[str, str]], filename: str = None) -> str:
        """Save collected headlines to CSV file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"reuters_headlines_{timestamp}.csv"

        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
        os.makedirs(data_dir, exist_ok=True)

        filepath = os.path.join(data_dir, filename)

        df = pd.DataFrame(headlines)
        df.to_csv(filepath, index=False, encoding='utf-8')

        self.logger.info(f"Saved {len(headlines)} headlines to {filepath}")
        return filepath


def main():
    """Main function to run the data collector."""
    collector = FinancialNewsCollector()
    headlines = collector.collect_headlines(max_pages=1)

    if headlines:
        filepath = collector.save_to_csv(headlines)
        print(f"Successfully collected {len(headlines)} headlines")
        print(f"Data saved to: {filepath}")
    else:
        print("No headlines were collected.")


if __name__ == "__main__":
    main()
