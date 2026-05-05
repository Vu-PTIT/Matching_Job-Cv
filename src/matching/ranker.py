import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def calculate_semantic_similarity(cv_embedding, jd_embeddings):
    """
    Computes cosine similarity between a CV embedding and a list of JD embeddings.
    """
    if len(cv_embedding.shape) == 1:
        cv_embedding = cv_embedding.reshape(1, -1)
    
    similarities = cosine_similarity(cv_embedding, jd_embeddings)
    return similarities[0]

def calculate_title_similarity(target_position, jd_title, vectorizer):
    """
    Computes semantic similarity specifically between the CV target position and JD title.
    """
    if not target_position or not jd_title:
        return 0.0
    
    pos_emb = vectorizer.encode(target_position)
    title_emb = vectorizer.encode(jd_title)
    
    return calculate_semantic_similarity(pos_emb, title_emb)[0]

def calculate_keyword_score(cv_text, jd_text):
    """
    Overhauled keyword match using a comprehensive tech stack list.
    Now penalizes JDs with too few keywords to avoid '1 match = 100%' bias.
    """
    common_tech_keywords = [
        # Languages
        'python', 'java', 'javascript', 'typescript', 'php', 'ruby', 'golang', 'rust', 'c++', 'c#', 'swift', 'kotlin',
        # Frameworks
        'fastapi', 'django', 'flask', 'spring', 'react', 'vue', 'angular', 'nodejs', 'laravel', 'rails', 'express',
        # Tools/DevOps
        'docker', 'kubernetes', 'aws', 'azure', 'gcp', 'jenkins', 'gitlab', 'github', 'ansible', 'terraform', 'cicd',
        # DB/Data
        'sql', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'pandas', 'numpy', 'pytorch', 'tensorflow',
        # General
        'backend', 'frontend', 'fullstack', 'mobile', 'devops', 'nlp', 'computer vision', 'machine learning', 'cloud'
    ]
    
    cv_text = cv_text.lower()
    jd_text = jd_text.lower()
    
    jd_keywords = [kw for kw in common_tech_keywords if kw in jd_text]
    cv_keywords = [kw for kw in common_tech_keywords if kw in cv_text]
    
    if not jd_keywords:
        return 0.0, []
    
    matches = [kw for kw in jd_keywords if kw in cv_keywords]
    
    # Smooth the score to penalize JDs with very few keywords
    # This prevents a JD with only 'sql' from getting 1.0
    score = len(matches) / max(len(jd_keywords), 5)
    
    return score, matches

def calculate_role_penalty(cv_title, jd_title):
    """
    Returns a penalty score if the CV and JD roles are fundamentally mismatched
    (e.g., AI Researcher matching a Tester Intern position).
    Returns a value between 0.0 (no penalty) and 1.0 (max penalty).
    """
    if not cv_title or not jd_title:
        return 0.0
    
    cv_title = cv_title.lower()
    jd_title = jd_title.lower()
    
    penalty = 0.0
    
    # 1. AI/Research Profile -> Tester/QC Role mismatch (High Penalty)
    ai_terms = ['ai', 'research', 'machine learning', 'nlp', 'vision', 'data scientist', 'algorithm']
    tester_terms = ['tester', 'qc', 'qa', 'test product', 'kiểm thử']
    
    if any(term in cv_title for term in ai_terms):
        if any(term in jd_title for term in tester_terms):
            penalty += 0.5
            
    # 2. Senior/Specialist Profile -> Intern Role mismatch (Medium Penalty)
    intern_terms = ['intern', 'thực tập', 'fresher', 'mới tốt nghiệp', 'trainee']
    # If the candidate has "Researcher" or "Engineer" they likely aren't looking for fundamental internships
    # (Unless they are explicitly looking for it, but here we prioritize matching skills to level)
    if any(term in cv_title for term in ['researcher', 'engineer', 'lead', 'senior']):
        if any(term in jd_title for term in intern_terms):
            penalty += 0.3
            
    return min(penalty, 1.0)

def hybrid_ranking(semantic_score, keyword_score, title_score, role_penalty=0.0, 
                   w_semantic=0.3, w_keyword=0.2, w_title=0.5):
    """
    Combines semantic, keyword, title scores and subtracts role penalty.
    Weights adjusted: Title (50%), Semantic (30%), Keyword (20%).
    """
    base_score = (w_semantic * semantic_score) + (w_keyword * keyword_score) + (w_title * title_score)
    
    # Apply penalty
    final_score = base_score - (0.5 * role_penalty) # Role penalty reduces score by up to 0.5
    
    return max(final_score, 0.0)
