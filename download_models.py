from transformers import pipeline
import os
import time

def download_model(model_name, max_retries=3):
    for attempt in range(max_retries):
        try:
            print(f"Attempt {attempt+1} to download {model_name}")
            # Use a smaller model variant and disable progress bars
            pipe = pipeline(
                "summarization",
                model=model_name,
                device=-1  # Use CPU
            )
            # Test the pipeline with a small text
            pipe("Test summary", max_length=5, min_length=1)
            print(f"Successfully downloaded and tested {model_name}")
            return True
        except Exception as e:
            print(f"Attempt {attempt+1} failed: {str(e)[:200]}")  # Truncate long error messages
            if attempt < max_retries - 1:
                time.sleep(10)  # Longer wait between retries
    return False

if __name__ == "__main__":
    # Try smaller models first
    models_to_try = [
        "sshleifer/distilbart-cnn-12-6",
        "facebook/bart-large-cnn", 
        "t5-small"
    ]
    
    for model in models_to_try:
        if download_model(model):
            break