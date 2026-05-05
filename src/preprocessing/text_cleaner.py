import re
from underthesea import word_tokenize

def clean_text(text):
    """Clean text by removing special characters and normalizing whitespace."""
    # Convert to lowercase
    text = text.lower()
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Replace newlines with spaces
    text = text.replace('\n', ' ')
    
    # Remove special characters but keep some common tech ones (+, #, .)
    # Added '.' here because 'node.js', 'react.js' are common
    text = re.sub(r'[^\w\s\+#\.]', ' ', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def tokenize_vietnamese(text):
    """Segment Vietnamese words using underthesea."""
    return word_tokenize(text, format="text")

def preprocess_document(text):
    """Full preprocessing pipeline: cleaning + tokenization."""
    cleaned = clean_text(text)
    tokenized = tokenize_vietnamese(cleaned)
    return tokenized

def extract_cv_info(raw_text):
    # Try common labels in both Vietnamese and English
    name_patterns = [r"HỌ VÀ TÊN:\s*(.*)", r"Full Name:\s*(.*)", r"Name:\s*(.*)"]
    position_patterns = [r"VỊ TRÍ MONG MUỐN:\s*(.*)", r"Target Position:\s*(.*)", r"Position:\s*(.*)"]
    
    name = "Unknown Candidate"
    for pattern in name_patterns:
        match = re.search(pattern, raw_text, re.IGNORECASE)
        if match:
            name = match.group(1).strip()
            break
    
    # If name still unknown, take the first non-empty line
    if name == "Unknown Candidate":
        lines = [line.strip() for line in raw_text.split('\n') if line.strip()]
        if lines:
            name = lines[0]

    position = ""
    for pattern in position_patterns:
        match = re.search(pattern, raw_text, re.IGNORECASE)
        if match:
            position = match.group(1).strip()
            break
            
    # If position still unknown, look for common professional titles in the first 15 lines
    if not position:
        common_titles = [
            'Researcher', 'Engineer', 'Developer', 'Specialist', 'Manager', 
            'Lead', 'Architect', 'Scientist', 'Analyst', 'Consultant'
        ]
        # Look at the first 15 non-empty lines
        lines = [line.strip() for line in raw_text.split('\n') if line.strip()][:15]
        for line in lines:
            # Check if any common title is in this line
            if any(title.lower() in line.lower() for title in common_titles):
                # Avoid using the name line or contact info
                if name.lower() not in line.lower() and '@' not in line and 'http' not in line:
                    # Try to extract just the title part (e.g., "AI Researcher at PTIT" -> "AI Researcher")
                    # We'll take the part before "at" or "specializing" etc.
                    clean_line = re.split(r'\s+at\s+|\s+specializing\s+|\s+with\s+', line, flags=re.IGNORECASE)[0]
                    position = clean_line.strip()
                    break
                    
    return name, position

if __name__ == "__main__":
    sample = "Chào bạn! Tôi là một Lập trình viên Python. Email của tôi là dungdq@example.com."
    print(f"Original: {sample}")
    print(f"Cleaned: {clean_text(sample)}")
    print(f"Tokenized: {preprocess_document(sample)}")
