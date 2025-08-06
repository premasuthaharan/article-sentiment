# Guardian API Setup Guide

## Getting Your Free Guardian API Key

The Guardian API provides free access to their high-quality journalism with generous rate limits perfect for sentiment analysis projects.

### Step 1: Register for API Access

### Step 2: Get Your API Key

### Step 3: Update Your Code

Replace the test API key in your code:

```python
# Before (test mode - limited functionality)
collector = FinancialNewsCollector(api_key="test")

# After (full access with your key)
collector = FinancialNewsCollector(api_key="your-actual-api-key-here")
```

## API Limits & Usage

### Free Tier Limits
- **Rate limit**: 12 requests per second
- **Daily limit**: 5,000 requests per day
- **Monthly limit**: 100,000 requests per month

### Available Sections for Financial Analysis
- `business` - Business news and company reports
- `economics` - Economic policy and analysis
- `money` - Personal finance and investment
- `global-development` - International economic development
- `world` - Global news with economic impact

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
