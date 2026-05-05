import docx2txt
import os
import io
from docx import Document

def extract_text_from_docx(docx_source):
    """
    Extracts text from a .docx file.
    docx_source can be a path (str) or a file-like object (BytesIO).
    """
    text = ""
    try:
        if isinstance(docx_source, (str, os.PathLike)):
            text = docx2txt.process(docx_source)
        else:
            # For file-like objects
            if hasattr(docx_source, 'seek'):
                docx_source.seek(0)
            
            # docx2txt doesn't directly support file-like objects as well as Document
            # So we use python-docx as a fallback or primary for streams
            doc = Document(docx_source)
            full_text = []
            for para in doc.paragraphs:
                full_text.append(para.text)
            text = '\n'.join(full_text)
            
    except Exception as e:
        print(f"[Parser] DOCX error: {e}")
        
    return text.strip()

if __name__ == "__main__":
    # Test
    test_path = "data/raw/cvs/test.docx"
    if os.path.exists(test_path):
        print(f"Testing with: {test_path}")
        extracted = extract_text_from_docx(test_path)
        print(f"Extracted ({len(extracted)} chars):")
        print(extracted[:500] + "..." if len(extracted) > 500 else extracted)
    else:
        print(f"Test file not found at {test_path}")
