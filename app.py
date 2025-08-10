from flask import Flask, render_template, request, redirect, url_for
from utils.scraper import get_articles_from_rss
import os
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer  # You can also try LexRankSummarizer or TextRankSummarizer
import nltk
from nltk.tokenize import PunktSentenceTokenizer
from transformers import pipeline
from functools import lru_cache
import requests
from bs4 import BeautifulSoup
import re


nltk.download('punkt')
app = Flask(__name__)

#summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

@lru_cache(maxsize=1)
def get_summarizer():
    try:
        return pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
    except Exception as e:
        print(f"Error loading main model: {e}")
        # Fallback to a smaller model
        return pipeline("summarization", model="t5-small")

def summarize_article(text):
    summarizer = get_summarizer()
    if not summarizer:
        return "Summarization service unavailable"
    
    try:
        # First try with the transformer model
        summary = summarizer(text, max_length=130, min_length=30, do_sample=False)
        if summary and len(summary) > 0:
            return summary[0]['summary_text']
        
        # If transformer fails, try extractive summarization as fallback
        return simple_extractive_summary(text)
        
    except Exception as e:
        print(f"Summarization error: {e}")
        return simple_extractive_summary(text)  # Fallback to extractive method

def simple_extractive_summary(text, num_sentences=3):
    """Basic extractive summarization as fallback"""
    try:
        sentences = nltk.sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return ' '.join(sentences)
        
        # Simple heuristic: take first few and last few sentences
        selected = sentences[:1] + sentences[-2:]
        return ' '.join(selected)
    except:
        # Final fallback - return first 200 characters
        return text[:200] + "..." if len(text) > 200 else text

# RSS feeds configuration
RSS_FEEDS = {
    "general": {
        "india": [
            "http://feeds.bbci.co.uk/news/world/asia/india/rss.xml",
            "https://www.thehindu.com/news/national/feeder/default.rss",
            "https://indianexpress.com/section/india/feed/",
        ],
        "international": [
            "http://feeds.bbci.co.uk/news/world/rss.xml",
            "https://www.thehindu.com/news/international/feeder/default.rss",
        ],
    },
    "politics": {
        "india": [
            "http://feeds.bbci.co.uk/news/politics/rss.xml",
            "https://www.thehindu.com/news/national/feeder/default.rss",
        ],
        "international": [
            "http://feeds.bbci.co.uk/news/politics/rss.xml",
            "https://www.thehindu.com/news/international/feeder/default.rss",
        ],
    },
    "technology": {
        "india": [
            "http://feeds.bbci.co.uk/news/technology/rss.xml",
            "https://www.thehindu.com/sci-tech/technology/feeder/default.rss",
        ],
        "international": [
            "http://feeds.bbci.co.uk/news/technology/rss.xml",
            "https://www.thehindu.com/sci-tech/technology/feeder/default.rss",
        ],
    },
    "sports": {
        "india": [
            "http://feeds.bbci.co.uk/news/sport/rss.xml",
            "https://www.thehindu.com/sport/feeder/default.rss",
        ],
        "international": [
            "http://feeds.bbci.co.uk/news/sport/rss.xml",
            "https://www.thehindu.com/sport/feeder/default.rss",
        ],
    },
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/articles', methods=['POST'])
def articles():
    region = request.form.get('region')
    category = request.form.get('category')
    
    if not region or not category:
        return redirect(url_for('index'))
    
    feed_urls = RSS_FEEDS.get(category, {}).get(region, [])
    articles = []
    
    for url in feed_urls:
        try:
            articles.extend(get_articles_from_rss(url))
            if len(articles) >= 20:  # Increased limit to 20 articles
                articles = articles[:20]
                break
        except Exception as e:
            print(f"Error fetching articles from {url}: {e}")
    
    return render_template('articles.html', articles=articles, region=region, category=category)

@app.route('/summary')
def summary():
    article_url = request.args.get('url')
    title = request.args.get('title')
    image_url = request.args.get('image_url')
    
    if not article_url:
        return redirect(url_for('index'))
    
    try:
        # First fetch the article content
        article_text = fetch_article_content(article_url)
        if not article_text:
            return render_template('summary.html', 
                                title=title, 
                                image_url=image_url, 
                                summary="Could not fetch article content. Please try another article.")
        
        # Then summarize the content
        summary_text = summarize_article(article_text)
        
        return render_template('summary.html', 
                            title=title, 
                            image_url=image_url, 
                            summary=summary_text)
    
    except Exception as e:
        print(f"Error in summary route: {e}")
        return render_template('summary.html',
                            title=title,
                            image_url=image_url,
                            summary="An error occurred while generating the summary.")


def fetch_article_content(url):
    """Fetch and clean article content from URL with better error handling"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept-Language': 'en-US,en;q=0.9'
        }
        
        # Try to get the article with a timeout
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()  # Raise exception for bad status codes
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove unwanted elements
        for element in soup(['script', 'style', 'nav', 'footer', 'iframe', 'aside']):
            element.decompose()
        
        # Try different selectors for main content
        selectors = [
            'article', 
            'main',
            '[itemprop="articleBody"]',
            '.article-content',
            '.post-content',
            '#article-body',
            '.story-content',
            '.article-text'
        ]
        
        for selector in selectors:
            article = soup.select_one(selector)
            if article:
                text = article.get_text()
                # Clean text
                text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
                text = re.sub(r'\[.*?\]|\(.*?\)', '', text)  # Remove brackets
                text = re.sub(r'<[^>]+>', '', text)  # Remove HTML tags
                text = re.sub(r'\bhttps?://\S+|www\.\S+', '', text)  # Remove URLs
                return text.strip()
        
        # Fallback to body text if no selectors worked
        text = soup.body.get_text()
        text = re.sub(r'\s+', ' ', text).strip()
        if len(text.split()) > 100:  # Only return if substantial content
            return text
        
        return None
        
    except requests.exceptions.RequestException as e:
        print(f"Network error fetching article: {e}")
    except Exception as e:
        print(f"Error parsing article: {e}")
    
    return None

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)