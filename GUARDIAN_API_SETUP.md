# Guardian API Setup Guide

## Getting Your Free Guardian API Key

The Guardian API provides free access to their high-quality journalism with generous rate limits perfect for sentiment analysis projects.

### Step 1: Register for API Access

1. Visit: **https://open-platform.theguardian.com/access/**
2. Click "Register for an API key"
3. Fill out the registration form:
   - **Name**: Your name
   - **Email**: Your email address
   - **Use case**: "Financial sentiment analysis research"
   - **Organization**: Your organization or "Individual"

### Step 2: Get Your API Key

1. Check your email for confirmation
2. Copy your API key (it looks like: `12345678-1234-1234-1234-123456789abc`)
3. Keep it secure - don't share it publicly!

### Step 3: Update Your Code

Replace the test API key in your code:

```python
# Before (test mode - limited functionality)
collector = FinancialNewsCollector(api_key="test")

# After (full access with your key)
collector = FinancialNewsCollector(api_key="your-actual-api-key-here")
```

### Step 4: Secure API Key Storage (IMPORTANT!)

**Never commit your API key to Git!** Here are secure methods to store it:

#### Option A: .env File (Recommended)

1. Create a `.env` file in your project root:
```bash
# Create .env file (already in .gitignore)
echo "GUARDIAN_API_KEY=your-actual-api-key-here" > .env
```

2. Install python-dotenv:
```bash
pip install python-dotenv
```

3. Use in your code:
```python
from dotenv import load_dotenv
import os

load_dotenv()  # Load .env file
api_key = os.getenv('GUARDIAN_API_KEY', 'test')
collector = FinancialNewsCollector(api_key=api_key)
```

#### Option B: System Environment Variable

```bash
# Add to your shell profile (~/.zshrc or ~/.bash_profile)
export GUARDIAN_API_KEY="your-actual-api-key-here"

# Reload your shell
source ~/.zshrc
```

```python
# Use in your code (no extra dependencies)
import os
api_key = os.getenv('GUARDIAN_API_KEY', 'test')
collector = FinancialNewsCollector(api_key=api_key)
```

#### Option C: Config File (Not Recommended)

If you must use a config file, ensure it's in .gitignore:

```python
# config/secrets.py (already in .gitignore)
GUARDIAN_API_KEY = "your-actual-api-key-here"
```

## API Limits & Usage

### Free Tier Limits
- **Rate limit**: 12 requests per second
- **Daily limit**: 5,000 requests per day
- **Monthly limit**: 100,000 requests per month

### Usage Tips
- ✅ Perfect for sentiment analysis projects
- ✅ Collect up to 50 articles per request
- ✅ Filter by section, date, keywords
- ✅ Access to 20+ years of archive
- ✅ Rich metadata included

### Available Sections for Financial Analysis
- `business` - Business news and company reports
- `economics` - Economic policy and analysis
- `money` - Personal finance and investment
- `global-development` - International economic development
- `world` - Global news with economic impact

## Example Usage

```python
from src.data_collector import FinancialNewsCollector

# Initialize with your API key
collector = FinancialNewsCollector(api_key="your-key-here")

# Collect recent business and economics articles
headlines = collector.collect_headlines(
    sections=["business", "economics", "money"],
    days_back=14,  # Last 2 weeks
    max_pages=5    # Up to 250 articles (50 per page)
)

# Save to CSV
filepath = collector.save_to_csv(headlines)
print(f"Collected {len(headlines)} articles from The Guardian")
```

## Troubleshooting

### Common Issues

1. **"Invalid API key" error**
   - Double-check your API key
   - Ensure no extra spaces or characters
   - Try regenerating your key

2. **Rate limit exceeded**
   - Reduce `max_pages` parameter
   - Increase `delay` between requests
   - Wait for rate limit reset (1 minute)

3. **No articles returned**
   - Check date range (use recent dates)
   - Try different sections
   - Verify section names are correct

### API Response Example

```json
{
  "response": {
    "status": "ok",
    "total": 150,
    "pages": 3,
    "results": [
      {
        "webTitle": "UK inflation falls to 2.8% as energy costs decline",
        "webUrl": "https://www.theguardian.com/business/article",
        "webPublicationDate": "2024-07-25T10:30:00Z",
        "sectionName": "Business",
        "fields": {
          "headline": "UK inflation falls to 2.8%",
          "trailText": "Bank of England data shows..."
        },
        "tags": [
          {"webTitle": "Inflation", "type": "keyword"},
          {"webTitle": "UK economy", "type": "keyword"}
        ]
      }
    ]
  }
}
```

## Benefits Over Web Scraping

| Feature | Guardian API | Web Scraping |
|---------|-------------|--------------|
| **Legal** | ✅ Explicitly allowed | ⚠️ Legal gray area |
| **Reliable** | ✅ Stable structure | ❌ Breaks with site changes |
| **Metadata** | ✅ Rich data included | ❌ Manual extraction |
| **Rate Limits** | ✅ Clear guidelines | ❌ Risk of blocking |
| **Support** | ✅ Documentation & help | ❌ No support |
| **Performance** | ✅ Fast JSON API | ❌ Slower HTML parsing |

## Next Steps

1. ✅ Get your API key
2. ✅ Update the data collector code
3. ✅ Test with a small request first
4. ✅ Run the full data collection pipeline
5. ✅ Proceed to sentiment analysis (Phase 2)

---

**The Guardian API provides a professional, ethical foundation for your sentiment analysis project!** 🚀
