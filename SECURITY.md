# 🔐 API Key Security Guide

## ⚠️ CRITICAL: Never Commit API Keys to Git!

This guide shows you how to securely store your Guardian API key and other sensitive information.

## 🚨 What NOT to Do

```python
# ❌ NEVER DO THIS - Hard-coded API key
api_key = "12345678-1234-1234-1234-123456789abc"  # EXPOSED IN GIT!

# ❌ NEVER DO THIS - API key in comments
# My Guardian API key: 12345678-1234-1234-1234-123456789abc

# ❌ NEVER DO THIS - API key in config files that get committed
config = {
    "guardian_api_key": "12345678-1234-1234-1234-123456789abc"
}
```

## ✅ Secure Methods

### Method 1: .env File (Recommended)

**Step 1:** Create `.env` file in project root:
```bash
# Create .env file (automatically ignored by Git)
cp .env.example .env
```

**Step 2:** Edit `.env` with your real API key:
```bash
# .env file content
GUARDIAN_API_KEY=your-actual-api-key-here
GUARDIAN_DELAY=0.2
DEBUG_MODE=false
```

**Step 3:** Use in your code:
```python
from dotenv import load_dotenv
import os

# Load environment variables from .env
load_dotenv()

# Get API key securely
api_key = os.getenv('GUARDIAN_API_KEY', 'test')
collector = FinancialNewsCollector(api_key=api_key)
```

**Step 4:** Verify .env is in .gitignore:
```bash
# Check that .env won't be committed
git status
# .env should NOT appear in the list
```

### Method 2: System Environment Variables

**Step 1:** Add to your shell profile:
```bash
# For Zsh (default on macOS)
echo 'export GUARDIAN_API_KEY="your-actual-key"' >> ~/.zshrc
source ~/.zshrc

# For Bash
echo 'export GUARDIAN_API_KEY="your-actual-key"' >> ~/.bash_profile
source ~/.bash_profile
```

**Step 2:** Use in code:
```python
import os

# Get from system environment
api_key = os.getenv('GUARDIAN_API_KEY', 'test')
if api_key == 'test':
    print("⚠️ Using test API key - set GUARDIAN_API_KEY environment variable")
```

### Method 3: macOS Keychain (Advanced)

```bash
# Store in keychain
security add-generic-password -a "$USER" -s "guardian_api_key" -w "your-actual-key"

# Retrieve in code (requires additional setup)
```

## 🔍 How to Check Your Security

### Test 1: Git Status Check
```bash
cd /Users/prema/coding/article-sentiment/article-sentiment
git status
# Ensure no sensitive files appear here
```

### Test 2: Search for Exposed Keys
```bash
# Search for potential API keys in your code
grep -r "guardian" --exclude-dir=.git --exclude="*.md" .
grep -r "api.key" --exclude-dir=.git .
```

### Test 3: .gitignore Validation
```bash
# Test that .env is ignored
echo "test" > .env
git status
# .env should NOT appear in untracked files
rm .env
```

## 🛡️ Security Best Practices

### 1. Environment Variable Hierarchy
```python
import os
from dotenv import load_dotenv

# Best practice: Multiple fallback methods
def get_api_key():
    # 1. Try system environment first
    api_key = os.getenv('GUARDIAN_API_KEY')
    
    if not api_key:
        # 2. Try .env file
        load_dotenv()
        api_key = os.getenv('GUARDIAN_API_KEY')
    
    if not api_key or api_key == 'test':
        # 3. Fallback to test mode with warning
        print("⚠️ No API key found - using test mode")
        return 'test'
    
    return api_key
```

### 2. Validation and Warnings
```python
def validate_api_key(api_key):
    if not api_key or api_key == 'test':
        print("🔑 Get your free Guardian API key:")
        print("   https://open-platform.theguardian.com/access/")
        return False
    
    # Guardian API keys are UUIDs
    import re
    pattern = r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
    if not re.match(pattern, api_key):
        print("⚠️ API key format doesn't match Guardian pattern")
        return False
    
    return True
```

### 3. Team Sharing (Safe Methods)
```bash
# ✅ Share .env.example (no real keys)
git add .env.example
git commit -m "Add environment variable template"

# ✅ Document in README how to get keys
# ✅ Use setup scripts that prompt for keys
```

## 🚨 If You Accidentally Commit a Key

### Immediate Steps:
1. **Revoke the API key** at Guardian dashboard immediately
2. **Generate a new API key**
3. **Remove from Git history**:
```bash
# Remove file completely from Git history
git filter-branch --force --index-filter \
'git rm --cached --ignore-unmatch file-with-key.txt' \
--prune-empty --tag-name-filter cat -- --all

# Force push (dangerous - coordinate with team)
git push --force-with-lease --all
```

### Prevention:
```bash
# Add pre-commit hook to scan for keys
# See: https://github.com/Yelp/detect-secrets
pip install detect-secrets
detect-secrets scan --all-files .
```

## 📋 Security Checklist

- [ ] ✅ API key stored in `.env` or environment variable
- [ ] ✅ `.env` file added to `.gitignore`
- [ ] ✅ No hard-coded keys in source code
- [ ] ✅ `.env.example` created for team reference
- [ ] ✅ Code includes fallback to test mode
- [ ] ✅ Warning messages for missing keys
- [ ] ✅ Git status shows no sensitive files
- [ ] ✅ Requirements include `python-dotenv`

## 🔧 Quick Setup Command

```bash
# Complete secure setup in one command
cd /Users/prema/coding/article-sentiment/article-sentiment
cp .env.example .env
echo "Now edit .env with your Guardian API key!"
echo "Get key at: https://open-platform.theguardian.com/access/"
```

---

**Remember: Security is not optional!** 🔒 Always protect your API keys and sensitive data.
