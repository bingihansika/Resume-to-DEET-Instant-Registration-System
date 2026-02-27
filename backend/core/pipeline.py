# ============================================================
# backend/core/pipeline.py
# Orchestrates the full Resume → DEET extraction pipeline.
# Ties together: Parser → NLP → Classifier → DEET Mapper
# ============================================================

import time
import uuid
from pathlib import Path
from loguru import logger

from .document_parser import DocumentParser
from .nlp_extractor import NLPExtractor
from .ai_classifier import AIClassifier
from .deet_mapper import DEETFormMapper


class ResumeProcessingPipeline:
    """
    Master pipeline class. Call process() with a file path to get full output.

    Flow:
        File → DocumentParser → NLPExtractor → AIClassifier → DEETFormMapper
    """

    def __init__(self):
        self.parser = DocumentParser()
        self.extractor = NLPExtractor()
        self.classifier = AIClassifier()
        self.deet_mapper = DEETFormMapper()

    def process(self, file_path: str, existing_profiles: list = None) -> dict:
        """
        Full pipeline: file → structured data + DEET payload.

        Args:
            file_path: Path to uploaded resume file.
            existing_profiles: List of {profile_id, embedding} for duplicate check.

        Returns:
            Complete processing result with all extracted data.
        """
        start_time = time.time()
        file_path = str(file_path)
        file_ext = Path(file_path).suffix.lstrip(".").lower()

        logger.info(f"Pipeline started | file={Path(file_path).name} | type={file_ext}")

        # ---- Step 1: Parse file to text ----
        raw_text, ocr_used = self.parser.parse(file_path, file_ext)

        if not raw_text or len(raw_text.strip()) < 50:
            logger.error("Extraction yielded insufficient text.")
            return {"success": False, "error": "Could not extract text from resume."}

        # ---- Step 2: NLP extraction ----
        extracted = self.extractor.extract(raw_text)

        # ---- Step 3: AI classification ----
        resume_type, type_conf = self.classifier.classify_resume_type(extracted)
        total_months = self.classifier.calculate_total_experience(extracted.get("experience", []))
        total_years = round(total_months / 12, 1)
        skill_categories = self.classifier.categorize_skills(extracted.get("skills", []))
        confidence_scores = self.classifier.compute_confidence_scores(extracted)
        review_fields = self.classifier.identify_review_fields(confidence_scores)

        # ---- Step 4: Duplicate detection ----
        embedding = None
        dup_result = {"is_duplicate": False, "similarity_score": 0.0, "duplicate_profile_id": None}
        try:
            embedding = self.classifier.generate_profile_embedding(extracted)
            if embedding and existing_profiles:
                dup_result = self.classifier.check_duplicate(embedding, existing_profiles)
        except Exception as e:
            logger.warning(f"Duplicate detection skipped: {e}")

        # ---- Step 5: DEET form mapping ----
        deet_payload = self.deet_mapper.map_to_deet(extracted, total_years)

        # ---- Flatten personal info for clean output ----
        clean_personal = {}
        for key, val in extracted.get("personal_info", {}).items():
            clean_personal[key] = val.get("value", "") if isinstance(val, dict) else val

        elapsed_ms = int((time.time() - start_time) * 1000)
        logger.success(f"Pipeline completed in {elapsed_ms}ms | type={resume_type} | review_fields={review_fields}")

        return {
            "success": True,
            "extraction_time_ms": elapsed_ms,
            "raw_text_length": len(raw_text),
            "ocr_used": ocr_used,

            # Structured data
            "personal_info": clean_personal,
            "education": extracted.get("education", []),
            "experience": extracted.get("experience", []),
            "skills": extracted.get("skills", []),
            "certifications": extracted.get("certifications", []),
            "languages": extracted.get("languages", []),
            "projects": extracted.get("projects", []),

            # AI metadata
            "resume_type": resume_type,
            "resume_type_confidence": type_conf,
            "total_experience_months": total_months,
            "total_experience_years": total_years,
            "skill_categories": skill_categories,
            "confidence_scores": confidence_scores,
            "needs_review": len(review_fields) > 0,
            "review_fields": review_fields,

            # Duplicate detection
            "is_duplicate": dup_result["is_duplicate"],
            "duplicate_profile_id": dup_result.get("duplicate_profile_id"),
            "similarity_score": dup_result.get("similarity_score", 0.0),

            # Profile embedding (for future duplicate checks)
            "profile_embedding": embedding,

            # DEET form ready
            "deet_payload": deet_payload,
        }
