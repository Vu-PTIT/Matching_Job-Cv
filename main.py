import os
import json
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

def main():
    # 1. Setup paths
    cv_path = "data/raw/cvs/marketing_cv.txt"
    jds_path = "data/raw/jds/jobs.json"
    
    # 2. Load and Preprocess CV
    print("--- Loading and Preprocessing CV ---")
    if not os.path.exists(cv_path):
        print(f"Error: {cv_path} not found.")
        return
        
    with open(cv_path, "r", encoding="utf-8") as f:
        cv_raw_text = f.read()
    
    cv_processed = preprocess_document(cv_raw_text)
    candidate_name, target_position = extract_cv_info(cv_raw_text)
    
    # 3. Load and Preprocess JDs
    print("--- Loading and Preprocessing JDs ---")
    if not os.path.exists(jds_path):
        print(f"Error: {jds_path} not found.")
        return
        
    with open(jds_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
        raw_jds = raw_data.get('data', [])
    
    jds_list = []
    for jd in raw_jds:
        # Construct content string from multiple fields to provide rich context for matching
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
        
        jds_list.append({
            'title': jd.get('tieuDe', 'Untitled'),
            'content': content
        })
    
    jd_texts = [jd['content'] for jd in jds_list]
    jds_processed = [preprocess_document(txt) for txt in jd_texts]
    
    # 4. Vectorize
    print("\n--- Vectorizing Documents (This may take a moment) ---")
    vectorizer = DocumentVectorizer()
    cv_embedding = vectorizer.encode(cv_processed)
    jd_embeddings = vectorizer.encode(jds_processed)
    
    # 5. Matching & Ranking
    print("\n--- Ranking Job Matches ---")
    semantic_scores = calculate_semantic_similarity(cv_embedding, jd_embeddings)
    
    results = []
    for i, jd in enumerate(jds_list):
        # Calculate individual scores
        keyword_score, matched_kws = calculate_keyword_score(cv_raw_text, jd['content'])
        title_score = calculate_title_similarity(target_position, jd['title'], vectorizer)
        
        # Calculate role penalty (e.g., AI Researcher vs Tester)
        role_penalty = calculate_role_penalty(target_position, jd['title'])
        
        # Calculate hybrid score
        final_score = hybrid_ranking(semantic_scores[i], keyword_score, title_score, role_penalty)
        
        results.append({
            "Job Title": jd['title'],
            "Semantic": round(semantic_scores[i], 4),
            "Title Match": round(title_score, 4),
            "Keywords": round(keyword_score, 4),
            "Role Penalty": round(role_penalty, 4),
            "Hybrid Score": round(final_score, 4),
            "Matched Skills": ", ".join(matched_kws)
        })
    
    # 6. Display & Save Results
    df = pd.DataFrame(results)
    df = df.sort_values(by="Hybrid Score", ascending=False)
    
    print("\nTop 10 Job Matches for CV:")
    print(f"Candidate: {candidate_name}")
    print(f"Target Position: {target_position if target_position else 'Not specified'}")
    print("-" * 50)
    print(df.head(10).to_string(index=False))
    print("-" * 50)
    
    # Save results to file
    output_path = "data/matching_results.csv"
    # Ensure directory exists (though data/ usually exists)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n[INFO] Results successfully saved to: {output_path}")

if __name__ == "__main__":
    main()
