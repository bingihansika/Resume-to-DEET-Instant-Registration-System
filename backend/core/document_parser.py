# ============================================================
# backend/core/document_parser.py
# Handles all file types: PDF, DOCX, images → clean text
# ============================================================

import os
import re
import time
import logging
from pathlib import Path
from typing import Tuple

from loguru import logger


class DocumentParser:
    """
    Converts uploaded resume files (PDF / DOCX / Image) into clean text.

    Strategy:
    - PDF: try pdfplumber first (native text). If text is sparse → OCR.
    - DOCX: use python-docx paragraph extraction.
    - Images: always use Tesseract OCR.
    """

    # Minimum character count to trust native PDF extraction
    MIN_NATIVE_TEXT_LENGTH = 200

    def parse(self, file_path: str, file_type: str) -> Tuple[str, bool]:
        """
        Parse a resume file into clean text.

        Args:
            file_path: Absolute path to file.
            file_type: One of 'pdf', 'docx', 'image'.

        Returns:
            Tuple of (cleaned_text, ocr_was_used).
        """
        start = time.time()
        file_type = file_type.lower().strip(".")

        if file_type == "pdf":
            text, ocr_used = self._parse_pdf(file_path)
        elif file_type in ("docx", "doc"):
            text, ocr_used = self._parse_docx(file_path)
        elif file_type in ("png", "jpg", "jpeg", "tiff", "bmp"):
            text, ocr_used = self._parse_image(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")

        cleaned = self._clean_text(text)
        elapsed = int((time.time() - start) * 1000)
        logger.info(f"Parsed {file_type} in {elapsed}ms | OCR={ocr_used} | chars={len(cleaned)}")
        return cleaned, ocr_used

    # ------------------------------------------------------------------
    # PDF Parsing
    # ------------------------------------------------------------------
    def _parse_pdf(self, file_path: str) -> Tuple[str, bool]:
        """Extract text from PDF. Falls back to Tesseract OCR if needed."""
        try:
            import pdfplumber
            text = ""
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"

            if len(text.strip()) >= self.MIN_NATIVE_TEXT_LENGTH:
                logger.debug("PDF: native text extraction succeeded.")
                return text, False

            logger.warning("PDF: native text too sparse — falling back to OCR.")
        except Exception as e:
            logger.warning(f"PDF native extraction failed: {e}")

        # Fallback: convert PDF pages to images → OCR
        return self._pdf_ocr(file_path)

    def _pdf_ocr(self, file_path: str) -> Tuple[str, bool]:
        """Convert PDF pages to images and run Tesseract OCR."""
        try:
            from pdf2image import convert_from_path
            import pytesseract

            pages = convert_from_path(file_path, dpi=300)
            full_text = ""
            for page_img in pages:
                page_text = pytesseract.image_to_string(
                    page_img,
                    lang="eng",
                    config="--psm 6"  # Assume a single block of text
                )
                full_text += page_text + "\n"
            return full_text, True
        except Exception as e:
            logger.error(f"PDF OCR failed: {e}")
            return "", True

    # ------------------------------------------------------------------
    # DOCX Parsing
    # ------------------------------------------------------------------
    def _parse_docx(self, file_path: str) -> Tuple[str, bool]:
        """Extract text from DOCX file."""
        try:
            from docx import Document
            doc = Document(file_path)
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

            # Also extract from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        paragraphs.append(row_text)

            return "\n".join(paragraphs), False
        except Exception as e:
            logger.error(f"DOCX parsing failed: {e}")
            return "", False

    # ------------------------------------------------------------------
    # Image Parsing
    # ------------------------------------------------------------------
    def _parse_image(self, file_path: str) -> Tuple[str, bool]:
        """Run Tesseract OCR on an image resume."""
        try:
            import pytesseract
            from PIL import Image

            img = Image.open(file_path)
            # Pre-process: convert to grayscale for better OCR accuracy
            img = img.convert("L")

            text = pytesseract.image_to_string(
                img,
                lang="eng",
                config="--psm 6 --oem 3"  # Auto page segmentation, LSTM engine
            )
            return text, True
        except Exception as e:
            logger.error(f"Image OCR failed: {e}")
            return "", True

    # ------------------------------------------------------------------
    # Text Cleaning
    # ------------------------------------------------------------------
    def _clean_text(self, text: str) -> str:
        """
        Clean raw extracted text:
        - Remove non-printable characters
        - Normalize whitespace / line breaks
        - Remove repeated separators (----, ====)
        - Fix OCR artifacts
        """
        if not text:
            return ""

        # Remove null bytes and control chars (except newline/tab)
        text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\x80-\xFF]", " ", text)

        # Replace Windows-style line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Remove separator lines (--- or === etc.)
        text = re.sub(r"[-=_*]{4,}", " ", text)

        # Collapse multiple spaces on same line
        text = re.sub(r"[ \t]{2,}", " ", text)

        # Collapse more than 2 consecutive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Strip leading/trailing whitespace from each line
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)

        return text.strip()
