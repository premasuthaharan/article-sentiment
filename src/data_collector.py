"""
Financial News Data Collector

This module collects financial news headlines using The Guardian API.
The Guardian API is free and explicitly allows developers to access their content.
Get your free API key at: https://open-platform.theguardian.com/access/
"""

import requests
import pandas as pd
import time
import logging
from datetime import datetime, timedelta
import os
from typing import List, Dict, Optional


class FinancialNewsCollector:
    """Collects financial news headlines from The Guardian API."""
    
    def __init__(self, api_key: str = "test", 
                 delay: float = 0.2):
        """
        Initialize the Guardian API news collector.
        
        Args:
            api_key: Guardian API key (get free at https://open-platform.theguardian.com/access/)
            delay: Delay between API requests (Guardian allows 12 requests per second)
        """
        self.api_key = api_key
        self.delay = delay
        self.base_url = "https://content.guardianapis.com/search"
        self.session = requests.Session()
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)    
    def fetch_articles(self, 
                      section: str = "business",
                      from_date: str = None,
                      page_size: int = 50,
                      page: int = 1) -> Optional[Dict]:
        """
        Fetch articles from The Guardian API.
        
        Args:
            section: Guardian section (business, economics, markets, etc.)
            from_date: ISO date string (YYYY-MM-DD) to fetch articles from
            page_size: Number of articles per request (max 50)
            page: Page number to fetch
            
        Returns:
            API response data or None if failed
        """
        if from_date is None:
            # Default to last 7 days
            from_date = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
        
        params = {
            'api-key': self.api_key,
            'section': section,
            'from-date': from_date,
            'page-size': page_size,
            'page': page,
            'show-fields': 'headline,trailText,byline,body',
            'show-tags': 'keyword',
            'order-by': 'newest'
        }
        
        try:
            self.logger.info(f"Fetching articles from Guardian API - Section: {section}, Page: {page}")
            response = self.session.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if data.get('response', {}).get('status') == 'ok':
                return data['response']
            else:
                self.logger.error(f"API error: {data}")
                return None
                
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Error fetching from Guardian API: {e}")
            return None
        except Exception as e:
            self.logger.error(f"Unexpected error: {e}")
            return None
    
    def extract_headlines(self, api_response: Dict) -> List[Dict[str, str]]:
        """
        Extract headlines and metadata from Guardian API response.
        
        Args:
            api_response: Guardian API response data
            
        Returns:
            List of dictionaries containing article data
        """
        headlines = []
        
        results = api_response.get('results', [])
        
        for article in results:
            try:
                # Extract basic info
                headline = article.get('webTitle', '')
                url = article.get('webUrl', '')
                publication_date = article.get('webPublicationDate', '')
                section_name = article.get('sectionName', '')
                
                # Extract additional fields if available
                fields = article.get('fields', {})
                trail_text = fields.get('trailText', '')
                byline = fields.get('byline', '')
                
                # Extract keywords/tags
                tags = article.get('tags', [])
                keywords = [tag.get('webTitle', '') for tag in tags if tag.get('type') == 'keyword']
                
                if headline:  # Only add if we have a headline
                    headlines.append({
                        'headline': headline,
                        'url': url,
                        'publication_date': publication_date,
                        'section': section_name,
                        'trail_text': trail_text,
                        'byline': byline,
                        'keywords': ', '.join(keywords),
                        'scraped_at': datetime.now().isoformat(),
                        'source': 'guardian_api'
                    })
                    
            except Exception as e:
                self.logger.warning(f"Error extracting article data: {e}")
                continue
        
        return headlines
    
    def collect_headlines(self, 
                         sections: List[str] = ["business", "economics"],
                         days_back: int = 7,
                         max_pages: int = 3) -> List[Dict[str, str]]:
        """
        Collect headlines from The Guardian API.
        
        Args:
            sections: List of Guardian sections to fetch from
            days_back: Number of days back to fetch articles
            max_pages: Maximum number of pages per section
            
        Returns:
            List of collected headlines
        """
        all_headlines = []
        from_date = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
        
        for section in sections:
            self.logger.info(f"Collecting from section: {section}")
            
            for page in range(1, max_pages + 1):
                api_response = self.fetch_articles(
                    section=section,
                    from_date=from_date,
                    page=page
                )
                
                if api_response is None:
                    self.logger.warning(f"Failed to fetch page {page} from section {section}")
                    continue
                
                headlines = self.extract_headlines(api_response)
                all_headlines.extend(headlines)
                
                self.logger.info(f"Collected {len(headlines)} headlines from {section} page {page}")
                
                # Check if we've reached the end
                total_pages = api_response.get('pages', 1)
                if page >= total_pages:
                    self.logger.info(f"Reached end of {section} section (page {page}/{total_pages})")
                    break
                
                # Rate limiting - Guardian allows 12 requests per second
                if page < max_pages:
                    time.sleep(self.delay)
        
        self.logger.info(f"Total headlines collected: {len(all_headlines)}")
        return all_headlines
    
    def save_to_csv(self, headlines: List[Dict[str, str]], filename: str = None) -> str:
        """Save collected headlines to CSV file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"guardian_headlines_{timestamp}.csv"
        
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
        os.makedirs(data_dir, exist_ok=True)
        
        filepath = os.path.join(data_dir, filename)
        
        df = pd.DataFrame(headlines)
        df.to_csv(filepath, index=False, encoding='utf-8')
        
        self.logger.info(f"Saved {len(headlines)} headlines to {filepath}")
        return filepath


def main():
    """Main function to run the data collector."""
    # Secure API key loading - multiple methods supported
    import os
    
    # Try loading from environment variable first
    api_key = os.getenv('GUARDIAN_API_KEY')
    
    if not api_key:
        # Try loading from .env file
        try:
            from dotenv import load_dotenv
            load_dotenv()
            api_key = os.getenv('GUARDIAN_API_KEY')
        except ImportError:
            print("💡 Tip: Install python-dotenv for .env file support: pip install python-dotenv")
    
    if not api_key or api_key == 'test':
        print("⚠️  WARNING: Using test API key (limited functionality)")
        print("🔑 To get full access:")
        print("   1. Get free API key: https://open-platform.theguardian.com/access/")
        print("   2. Set environment variable: export GUARDIAN_API_KEY='your-key'")
        print("   3. Or create .env file with: GUARDIAN_API_KEY=your-key")
        api_key = 'test'
    else:
        print("✅ Guardian API key loaded successfully")
    
    collector = FinancialNewsCollector(api_key=api_key)
    
    # Collect headlines from business and economics sections
    headlines = collector.collect_headlines(
        sections=["business", "economics"],
        days_back=7,
        max_pages=2
    )
    
    if headlines:
        filepath = collector.save_to_csv(headlines)
        print(f"Successfully collected {len(headlines)} headlines")
        print(f"Data saved to: {filepath}")
        
        # Display sample headlines
        df = pd.DataFrame(headlines)
        print("\nSample headlines:")
        print(df[['headline', 'section', 'publication_date']].head())
    else:
        print("No headlines were collected. Please check your API key and internet connection.")


if __name__ == "__main__":
    main()
