from src.preprocessing.text_cleaner import extract_cv_info

cv_path = "data/raw/cvs/dungcv.txt"
with open(cv_path, "r", encoding="utf-8") as f:
    cv_text = f.read()

name, pos = extract_cv_info(cv_text)
print(f"Extracted Name: '{name}'")
print(f"Extracted Position: '{pos}'")
