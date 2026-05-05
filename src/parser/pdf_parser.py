import fitz  # PyMuPDF
import pdfplumber
import os
import io

def extract_text_from_pdf(pdf_source):
    """
    Extracts text from a PDF file using multiple engines for better robustness.
    pdf_source can be a path (str) or a file-like object (BytesIO).
    """
    text = ""
    
    # 1. Try PyMuPDF (fitz) first - usually faster and more accurate for text
    try:
        if isinstance(pdf_source, (str, os.PathLike)):
            doc = fitz.open(pdf_source)
        else:
            # Assume it's a file-like object
            # If it's a BytesIO, we need to read from the beginning
            if hasattr(pdf_source, 'seek'):
                pdf_source.seek(0)
            
            # fitz.open(stream=...) handles bytes
            content = pdf_source.read() if hasattr(pdf_source, 'read') else pdf_source
            doc = fitz.open(stream=content, filetype="pdf")
            
        for page in doc:
            text += page.get_text() + "\n"
        doc.close()
        
        # If we got substantial text, return it
        if len(text.strip()) > 50:
            return text.strip()
            
    except Exception as e:
        print(f"[Parser] PyMuPDF error: {e}")
        
    # 2. Fallback to pdfplumber if PyMuPDF failed or returned very little text
    try:
        # Reset source if it's a file-like object
        if hasattr(pdf_source, 'seek'):
            pdf_source.seek(0)
            
        with pdfplumber.open(pdf_source) as pdf:
            plumber_text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    plumber_text += page_text + "\n"
            
            # If pdfplumber found more text, use it
            if len(plumber_text.strip()) > len(text.strip()):
                text = plumber_text
    except Exception as e:
        print(f"[Parser] pdfplumber error: {e}")
            
    return text.strip()

if __name__ == "__main__":
    # Test with a dummy path if exists
    test_path = "data/raw/cvs/test.pdf"
    if os.path.exists(test_path):
        print(f"Testing with: {test_path}")
        extracted = extract_text_from_pdf(test_path)
        print(f"Extracted ({len(extracted)} chars):")
        print(extracted[:500] + "..." if len(extracted) > 500 else extracted)
    else:
        print(f"Test file not found at {test_path}")

