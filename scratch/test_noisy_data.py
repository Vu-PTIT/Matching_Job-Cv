import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing.text_cleaner import preprocess_document

def test_noisy_cv():
    cv_path = "data/raw/cvs/noisy_cv.txt"
    with open(cv_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    print("--- NOISY CV PREPROCESSING TEST ---")
    print(f"File: {cv_path}")
    print(f"Original Length: {len(content)} characters")
    
    processed = preprocess_document(content)
    print("\nProcessed Snippet (first 500 chars):")
    print(processed[:500] + "...")
    print(f"\nProcessed Length: {len(processed)} characters")

def test_noisy_jd():
    import json
    jd_path = "data/raw/jds/noisy_jobs.json"
    with open(jd_path, "r", encoding="utf-8") as f:
        jobs = json.load(f)
    
    print("\n--- NOISY JD PREPROCESSING TEST ---")
    for job in jobs:
        print(f"\nJob ID: {job['id']} - Title: {job['title']}")
        processed = preprocess_document(job['content'])
        print(f"Processed Snippet: {processed[:300]}...")

if __name__ == "__main__":
    test_noisy_cv()
    test_noisy_jd()
