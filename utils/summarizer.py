from nltk.tokenize import sent_tokenize, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from gensim.summarization import summarize as textrank_summarize
from transformers import pipeline
import nltk
import requests
from bs4 import BeautifulSoup
import re
from heapq import nlargest
from functools import lru_cache
import os


# Download NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Initialize summarizer with strict length control
bert_summarizer = None
MAX_INPUT_LENGTH = 10000  # characters
TARGET_SUMMARY_LENGTH = 100  # words
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

@lru_cache(maxsize=1)
def get_summarizer():
    """Cache the summarizer model with multiple fallback options"""
    models_to_try = [
        ("sshleifer/distilbart-cnn-12-6", {"device": -1}),  # First try smaller model
        ("facebook/bart-large-cnn", {"device": -1}),        # Then original choice
        ("t5-small", {"device": -1})                        # Final fallback
    ]
    
    for model_name, kwargs in models_to_try:
        try:
            print(f"Attempting to load model: {model_name}")
            return pipeline(
                "summarization",
                model=model_name,
                **kwargs
            )
        except Exception as e:
            print(f"Failed to load {model_name}: {str(e)[:200]}")  # Truncate long error messages
    
    print("All model loading attempts failed")
    return None


def clean_text(text):
    """More aggressive cleaning for better summarization"""
    text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
    text = re.sub(r'\[.*?\]|\(.*?\)', '', text)  # Remove brackets and parens
    text = re.sub(r'<[^>]+>', '', text)  # Remove HTML tags
    text = re.sub(r'\bhttps?://\S+|www\.\S+', '', text)  # Remove URLs
    text = re.sub(r'[^\w\s.,;:!?\'-]', '', text)  # Keep only essential punctuation
    return text.strip()

def truncate_text(text, max_length=MAX_INPUT_LENGTH):
    """Ensure we don't process extremely long documents"""
    return text[:max_length] if len(text) > max_length else text

def fetch_article_content(url):
    """Fetch and clean article content from URL"""
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove unwanted elements
        for element in soup(['script', 'style', 'nav', 'footer']):
            element.decompose()
        
        # Get main content
        article = soup.find('article') or soup.find('main') or soup
        text = article.get_text()
        
        # Clean text
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        text = re.sub(r'<[^>]+>', '', text)  # Remove HTML tags
        return text.strip()
    except Exception as e:
        print(f"Error fetching article: {e}")
        return None

def tfidf_summarize(text, word_limit=TARGET_SUMMARY_LENGTH):
    """More efficient TF-IDF summarization with strict length control"""
    sentences = sent_tokenize(text)
    if len(sentences) <= 3:
        return ' '.join(sentences)
    
    # Pre-filter very short/long sentences
    sentences = [s for s in sentences if 10 < len(word_tokenize(s)) < 50]
    
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    try:
        sentence_vectors = vectorizer.fit_transform(sentences)
        sentence_scores = np.array(sentence_vectors.sum(axis=1)).flatten()
        
        # Select top sentences without exceeding word limit
        selected_indices = []
        word_count = 0
        for idx in nlargest(len(sentences), range(len(sentences)), 
                          key=lambda x: sentence_scores[x]):
            s_words = word_tokenize(sentences[idx])
            if word_count + len(s_words) <= word_limit:
                selected_indices.append(idx)
                word_count += len(s_words)
            if word_count >= word_limit:
                break
                
        selected_indices.sort()
        return ' '.join([sentences[i] for i in selected_indices])
    except:
        return None

def get_bert_summarizer():
    global bert_summarizer
    if bert_summarizer is None:
        # Using a more efficient model for your 8GB RAM
        bert_summarizer = pipeline(
            "summarization", 
            model="facebook/bart-large-cnn",  # Lighter than BART-large
            device=-1  # Use CPU (better for 8GB RAM)
        )
    return bert_summarizer

def bert_summarize(text, word_limit=TARGET_SUMMARY_LENGTH):
    """Strict length-controlled BERT summarization"""
    try:
        summarizer = get_bert_summarizer()
        
        # Calculate token counts for precise length control
        words = word_tokenize(text)
        if len(words) > 1024:  # Model's max token limit
            text = ' '.join(words[:1024])
        
        # Dynamic length calculation
        min_len = max(30, int(word_limit * 0.7))
        max_len = min(150, int(word_limit * 1.3))
        
        summary = summarizer(
            text,
            max_length=max_len,
            min_length=min_len,
            do_sample=False,
            truncation=True
        )
        
        # Post-process to ensure word limit
        summary_text = summary[0]['summary_text']
        summary_words = word_tokenize(summary_text)
        if len(summary_words) > word_limit:
            return ' '.join(summary_words[:word_limit])
        return summary_text
    except Exception as e:
        print(f"Error in BERT summarization: {e}")
        return None


def summarize_article(url):
    """Main summarization function with proper error handling"""
    # First get article content
    text = fetch_article_content(url)
    if not text or len(text.split()) < 50:
        return "Could not fetch sufficient article content."
    
    # Then get summarizer
    summarizer = get_summarizer()
    if not summarizer:
        return "Summarization service unavailable"
    
    # Adjust lengths based on input
    words = text.split()
    max_length = min(130, len(words)//2)
    min_length = min(30, max_length//2)
    
    try:
        summary = summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True
        )
        return summary[0]['summary_text']
    except Exception as e:
        print(f"Summarization error: {e}")
        return "Error generating summary"