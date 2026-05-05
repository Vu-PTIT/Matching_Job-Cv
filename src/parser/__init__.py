import os
import io
from .pdf_parser import extract_text_from_pdf
from .docx_parser import extract_text_from_docx

def extract_text(source, filename=None):
    """
    Unified function to extract text from various file formats.
    
    Args:
        source: File path (str) or file-like object (BytesIO).
        filename: Original filename to determine the format. If None and source is str, uses source.
    """
    if filename is None and isinstance(source, str):
        filename = source
        
    if not filename:
        return ""
        
    ext = filename.lower().split('.')[-1]
    
    if ext == 'pdf':
        return extract_text_from_pdf(source)
    elif ext in ['docx', 'doc']:
        return extract_text_from_docx(source)
    elif ext == 'txt':
        if isinstance(source, str):
            with open(source, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read()
        else:
            if hasattr(source, 'seek'):
                source.seek(0)
            content = source.read()
            if isinstance(content, bytes):
                return content.decode('utf-8', errors='ignore')
            return content
    else:
        # Default to trying to read as text if it's a known text extension or unknown
        try:
            if isinstance(source, str):
                with open(source, 'r', encoding='utf-8', errors='ignore') as f:
                    return f.read()
            else:
                if hasattr(source, 'seek'):
                    source.seek(0)
                content = source.read()
                if isinstance(content, bytes):
                    return content.decode('utf-8', errors='ignore')
                return content
        except:
            return ""

__all__ = ['extract_text', 'extract_text_from_pdf', 'extract_text_from_docx']
