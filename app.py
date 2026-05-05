import os
import json
import io
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd

from src.preprocessing.text_cleaner import preprocess_document, extract_cv_info
from src.models.vectorizer import DocumentVectorizer
from src.matching.ranker import (
    calculate_semantic_similarity, 
    calculate_keyword_score, 
    calculate_title_similarity,
    calculate_role_penalty,
    hybrid_ranking
)
from src.parser import extract_text

app = FastAPI(title="CV-JD Matching API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global vectorizer (initialized once)
print("Initializing Document Vectorizer...")
vectorizer = DocumentVectorizer()
print("Vectorizer Ready.")

def format_salary(min_sal, max_sal):
    if not min_sal and not max_sal:
        return "Negotiable"
    
    def to_m(val):
        if val >= 1000000:
            return f"{val/1000000:.0f}M"
        return f"{val}"

    if min_sal and max_sal:
        return f"{to_m(min_sal)} - {to_m(max_sal)} VND"
    if min_sal:
        return f"From {to_m(min_sal)} VND"
    if max_sal:
        return f"Up to {to_m(max_sal)} VND"
    return "Negotiable"

def load_jds():
    jds_path = "data/raw/jds/jobs.json"
    if not os.path.exists(jds_path):
        jds_dir = "data/raw/jds/"
        if os.path.exists(jds_dir):
            files = [f for f in os.listdir(jds_dir) if f.endswith('.json')]
            if files:
                jds_path = os.path.join(jds_dir, files[0])
            else:
                return []
        else:
            return []
            
    with open(jds_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
        raw_jds = raw_data.get('data', [])
    
    jds_list = []
    for jd in raw_jds:
        content_parts = [
            jd.get('tieuDe', ''),
            jd.get('viTriChuyenMon', ''),
            jd.get('kienThucNganhNghe', ''),
            jd.get('moTa', ''),
            jd.get('yeuCauCongViec', ''),
            jd.get('capBac', ''),
            jd.get('kinhNghiem', ''),
            jd.get('nganhNghe', '')
        ]
        content = "\n".join([p for p in content_parts if p])
        
        # Enhanced info extraction
        location = jd.get('diaDiemLamViec') or jd.get('diaDiem') or 'Not specified'
        
        # Try to extract company name from location if it follows "Company - Address" pattern
        company = 'Unknown'
        if location and (' - ' in location or ' – ' in location):
            sep = ' - ' if ' - ' in location else ' – '
            company = location.split(sep)[0].strip()
        
        salary = format_salary(jd.get('mucLuongToiThieu'), jd.get('mucLuongToiDa'))

        jds_list.append({
            'id': jd.get('idJob', jd.get('_id', 'N/A')),
            'title': jd.get('tieuDe', 'Untitled'),
            'content': content,
            'company': company,
            'location': location,
            'salary': salary
        })
    return jds_list


@app.get("/api/jds")
async def get_jds():
    jds = load_jds()
    return {"jds": jds}

@app.post("/api/match")
async def match_cv(file: Optional[UploadFile] = File(None), text: Optional[str] = Form(None)):
    cv_raw_text = ""
    filename = "text_input.txt"
    
    if file:
        filename = file.filename
        content = await file.read()
        print(f"--- Received Match Request: {filename} ({len(content)} bytes) ---")
        
        # Use the unified parser
        cv_raw_text = extract_text(io.BytesIO(content), filename)
    elif text:
        print(f"--- Received Match Request: Text Input ({len(text)} chars) ---")
        cv_raw_text = text
    else:
        return {"error": "No CV provided"}

    if not cv_raw_text or len(cv_raw_text.strip()) < 10:
        print(f"Error: Could not extract meaningful text from {filename}")
        return {"error": f"Could not extract text from {filename}. File might be empty or in an unsupported format."}

    print(f"Extracted {len(cv_raw_text)} characters from {filename}")


    cv_processed = preprocess_document(cv_raw_text)
    candidate_name, target_position = extract_cv_info(cv_raw_text)
    
    jds = load_jds()
    if not jds:
        return {"error": "No JDs found in database"}
        
    jd_texts = [jd['content'] for jd in jds]
    jds_processed = [preprocess_document(txt) for txt in jd_texts]
    
    cv_embedding = vectorizer.encode(cv_processed)
    jd_embeddings = vectorizer.encode(jds_processed)
    
    semantic_scores = calculate_semantic_similarity(cv_embedding, jd_embeddings)
    
    results = []
    for i, jd in enumerate(jds):
        keyword_score, matched_kws = calculate_keyword_score(cv_raw_text, jd['content'])
        title_score = calculate_title_similarity(target_position, jd['title'], vectorizer)
        role_penalty = calculate_role_penalty(target_position, jd['title'])
        final_score = hybrid_ranking(semantic_scores[i], keyword_score, title_score, role_penalty)
        
        results.append({
            "job_id": jd['id'],
            "job_title": jd['title'],
            "company": jd['company'],
            "location": jd['location'],
            "salary": jd['salary'],
            "scores": {
                "semantic": round(float(semantic_scores[i]), 4),
                "title_match": round(float(title_score), 4),
                "keyword": round(float(keyword_score), 4),
                "role_penalty": round(float(role_penalty), 4),
                "hybrid": round(float(final_score), 4)
            },
            "matched_skills": matched_kws
        })
    
    # Sort results by hybrid score
    results.sort(key=lambda x: x['scores']['hybrid'], reverse=True)
    
    return {
        "candidate": {
            "name": candidate_name,
            "position": target_position
        },
        "results": results
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9988)
