"""
pdf_parser.py
-------------
Handles PDF text extraction using PyPDF2.
Provides robust text extraction with error handling for various PDF formats.
"""

import PyPDF2
import io
import re
from typing import Optional


def extract_text_from_pdf(pdf_file) -> str:
    """
    Extract all text content from an uploaded PDF file.

    Args:
        pdf_file: A file-like object (e.g., from Streamlit's file_uploader)

    Returns:
        Extracted text as a single cleaned string.

    Raises:
        ValueError: If the file cannot be read or no text is found.
    """
    try:
        # Read bytes from uploaded file
        pdf_bytes = pdf_file.read()
        pdf_stream = io.BytesIO(pdf_bytes)

        reader = PyPDF2.PdfReader(pdf_stream)

        if len(reader.pages) == 0:
            raise ValueError("The PDF file contains no pages.")

        extracted_pages = []

        for page_num, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    extracted_pages.append(page_text)
            except Exception as e:
                # Skip pages that fail to parse rather than crashing
                continue

        if not extracted_pages:
            raise ValueError(
                "No readable text found in the PDF. "
                "The file may be scanned or image-based."
            )

        raw_text = "\n".join(extracted_pages)
        cleaned_text = clean_extracted_text(raw_text)

        return cleaned_text

    except PyPDF2.errors.PdfReadError as e:
        raise ValueError(f"Could not read PDF file: {str(e)}")
    except Exception as e:
        raise ValueError(f"PDF extraction failed: {str(e)}")


def clean_extracted_text(text: str) -> str:
    """
    Clean and normalize raw PDF-extracted text.

    Handles common PDF extraction artifacts like:
    - Excessive whitespace and blank lines
    - Hyphenated line breaks
    - Non-printable characters

    Args:
        text: Raw text from PDF extraction.

    Returns:
        Cleaned, normalized string.
    """
    # Remove non-printable characters except newlines and tabs
    text = re.sub(r'[^\x20-\x7E\n\t]', ' ', text)

    # Rejoin hyphenated word breaks (e.g., "experi-\nence" -> "experience")
    text = re.sub(r'-\n(\w)', r'\1', text)

    # Normalize multiple spaces to single space
    text = re.sub(r'[ \t]+', ' ', text)

    # Normalize more than 2 consecutive newlines to 2
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)

    # Final strip
    text = text.strip()

    return text


def get_pdf_metadata(pdf_file) -> dict:
    """
    Extract metadata from a PDF file (author, title, pages, etc.).

    Args:
        pdf_file: A file-like object.

    Returns:
        Dictionary with metadata fields.
    """
    try:
        pdf_bytes = pdf_file.read()
        pdf_stream = io.BytesIO(pdf_bytes)
        reader = PyPDF2.PdfReader(pdf_stream)

        meta = reader.metadata or {}
        return {
            "num_pages": len(reader.pages),
            "title": meta.get("/Title", "N/A"),
            "author": meta.get("/Author", "N/A"),
            "creator": meta.get("/Creator", "N/A"),
        }
    except Exception:
        return {"num_pages": "Unknown", "title": "N/A", "author": "N/A", "creator": "N/A"}
