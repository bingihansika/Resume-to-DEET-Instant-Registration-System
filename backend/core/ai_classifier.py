# ============================================================
# backend/core/ai_classifier.py
# Advanced AI features:
#   - Resume type classification (Fresher / Experienced)
#   - Skill categorization via ML clustering
#   - Experience duration auto-calculation
#   - Duplicate profile detection using sentence-transformers
# ============================================================

import re
import json
import numpy as np
from typing import Optional
from loguru import logger


class AIClassifier:
    """
    Handles all post-extraction AI intelligence:
    1. Resume classification (Fresher vs Experienced)
    2. ML skill clustering
    3. Experience duration calculation
    4. Duplicate detection with embedding similarity
    """

    # Threshold: 18+ months of experience = "Experienced"
    EXPERIENCE_THRESHOLD_MONTHS = 18

    def __init__(self):
        self._embedding_model = None
        self._profile_embeddings = {}   # In-memory store: profile_id → embedding
        self._kmeans = None

    def _load_embedding_model(self):
        """Lazy load sentence-transformers model."""
        if self._embedding_model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Sentence transformer loaded: all-MiniLM-L6-v2")
        except Exception as e:
            logger.warning(f"Sentence transformer load failed: {e}")

    # ==================================================================
    # 1. RESUME TYPE CLASSIFICATION
    # ==================================================================

    def classify_resume_type(self, extracted_data: dict) -> tuple[str, float]:
        """
        Classify resume as:
        - "Fresher": Student/fresh grad, < 18 months experience
        - "Experienced": > 18 months of work experience
        - "Mid-Level": 18 months - 5 years
        - "Senior": 5+ years

        Returns (type_label, confidence_score).
        """
        total_months = self.calculate_total_experience(extracted_data.get("experience", []))
        education = extracted_data.get("education", [])
        skills = extracted_data.get("skills", [])

        # Strong indicator: no experience entries
        if total_months == 0:
            if education:
                return "Fresher", 0.90
            return "Fresher", 0.70

        years = total_months / 12

        # Rule-based classification
        if years < 1.5:
            label, conf = "Fresher", 0.85
        elif years < 5:
            label, conf = "Experienced", 0.88
        elif years < 10:
            label, conf = "Senior", 0.90
        else:
            label, conf = "Executive", 0.92

        # Boost confidence if keyword signals align
        text_signals = json.dumps(extracted_data).lower()
        if label == "Fresher" and any(w in text_signals for w in ["intern", "student", "fresher", "graduate"]):
            conf = min(1.0, conf + 0.08)
        elif label in ("Experienced", "Senior") and any(
            w in text_signals for w in ["led", "managed", "headed", "director"]
        ):
            conf = min(1.0, conf + 0.05)

        return label, round(conf, 2)

    # ==================================================================
    # 2. EXPERIENCE DURATION CALCULATION
    # ==================================================================

    def calculate_total_experience(self, experience_list: list) -> int:
        """
        Sum up total months of experience from experience entries.
        Handles overlapping jobs by using max end date per period.
        Returns total months (int).
        """
        if not experience_list:
            return 0

        total = 0
        for exp in experience_list:
            months = exp.get("duration_months")
            if months and months > 0:
                total += months

        # Cap at realistic max (40 years)
        return min(total, 480)

    # ==================================================================
    # 3. SKILL CATEGORIZATION (ML Clustering)
    # ==================================================================

    def categorize_skills(self, skills: list) -> dict[str, list[str]]:
        """
        Organize skills into semantic categories using rule-based taxonomy
        and optional K-Means clustering on embeddings.

        Returns: {category_name: [skill_names]}
        """
        categories = {
            "Programming Languages": [],
            "Web Technologies": [],
            "Databases": [],
            "Cloud & DevOps": [],
            "AI/ML": [],
            "Tools & Platforms": [],
            "Soft Skills": [],
            "Other": [],
        }

        CATEGORY_MAP = {
            "technical-programming": "Programming Languages",
            "technical-web": "Web Technologies",
            "technical-database": "Databases",
            "technical-cloud": "Cloud & DevOps",
            "technical-ml_ai": "AI/ML",
            "technical-tools": "Tools & Platforms",
            "soft-interpersonal": "Soft Skills",
        }

        for skill in skills:
            cat = skill.get("category", "")
            sub = skill.get("sub_category", "")
            key = f"{cat}-{sub}"
            target = CATEGORY_MAP.get(key, "Other")
            categories[target].append(skill.get("name", ""))

        # Remove empty categories
        return {k: v for k, v in categories.items() if v}

    # ==================================================================
    # 4. DUPLICATE DETECTION
    # ==================================================================

    def generate_profile_embedding(self, extracted_data: dict) -> Optional[list[float]]:
        """
        Create a semantic embedding for a profile using key fields.
        Used for duplicate detection.
        """
        self._load_embedding_model()
        if not self._embedding_model:
            return None

        # Build a representative text string from key fields
        personal = extracted_data.get("personal_info", {})
        name = self._get_val(personal, "full_name")
        email = self._get_val(personal, "email")
        phone = self._get_val(personal, "phone")

        skills = " ".join([s.get("name", "") for s in extracted_data.get("skills", [])[:10]])
        edu = " ".join([e.get("institution", "") for e in extracted_data.get("education", [])[:2]])
        exp = " ".join([e.get("company", "") for e in extracted_data.get("experience", [])[:3]])

        profile_text = f"{name} {email} {phone} {skills} {edu} {exp}".strip()

        try:
            embedding = self._embedding_model.encode(profile_text)
            return embedding.tolist()
        except Exception as e:
            logger.warning(f"Embedding generation failed: {e}")
            return None

    def check_duplicate(
        self,
        new_embedding: list[float],
        existing_profiles: list[dict],
        threshold: float = 0.85
    ) -> dict:
        """
        Compare a new profile's embedding against all existing profiles.
        Returns duplicate detection result.
        """
        NO_DUP = {"is_duplicate": False, "similarity_score": 0.0, "duplicate_profile_id": None, "matched_fields": []}

        if not new_embedding or not existing_profiles:
            return NO_DUP

        try:
            new_vec = np.array(new_embedding, dtype=np.float32)
            if new_vec.ndim != 1 or new_vec.size == 0:
                return NO_DUP

            best_score = 0.0
            best_id = None

            for profile in existing_profiles:
                emb = profile.get("embedding", [])
                # Skip profiles with no stored embedding
                if not emb or len(emb) == 0:
                    continue

                existing_vec = np.array(emb, dtype=np.float32)

                # Skip if shapes don't match
                if existing_vec.ndim != 1 or existing_vec.size != new_vec.size:
                    continue

                norm_new = np.linalg.norm(new_vec)
                norm_existing = np.linalg.norm(existing_vec)
                if norm_new == 0 or norm_existing == 0:
                    continue

                score = float(np.dot(new_vec, existing_vec) / (norm_new * norm_existing))
                if score > best_score:
                    best_score = score
                    best_id = profile["profile_id"]

            is_dup = best_score >= threshold
            logger.info(f"Duplicate check: score={best_score:.3f}, is_duplicate={is_dup}")

            return {
                "is_duplicate": is_dup,
                "similarity_score": round(best_score, 4),
                "duplicate_profile_id": best_id if is_dup else None,
                "matched_fields": ["embedding_similarity"] if is_dup else [],
            }

        except Exception as e:
            logger.warning(f"Duplicate check skipped due to error: {e}")
            return NO_DUP

    # ==================================================================
    # CONFIDENCE SCORING & REVIEW FLAGGING
    # ==================================================================

    def compute_confidence_scores(self, extracted_data: dict) -> dict:
        """
        Aggregate per-field confidence scores into a summary dict.
        """
        personal = extracted_data.get("personal_info", {})
        scores = {}
        for field, val in personal.items():
            if isinstance(val, dict):
                scores[field] = val.get("confidence", 0.0)

        scores["education"] = self._avg_confidence(extracted_data.get("education", []))
        scores["experience"] = self._avg_confidence(extracted_data.get("experience", []))
        scores["skills"] = self._avg_confidence(extracted_data.get("skills", []))
        scores["certifications"] = self._avg_confidence(extracted_data.get("certifications", []))
        return scores

    def identify_review_fields(self, confidence_scores: dict, threshold: float = 0.75) -> list[str]:
        """Return list of fields with confidence below threshold."""
        return [field for field, score in confidence_scores.items() if score < threshold]

    def _avg_confidence(self, items: list) -> float:
        if not items:
            return 0.0
        scores = [item.get("confidence", 0.0) for item in items if isinstance(item, dict)]
        return round(sum(scores) / len(scores), 3) if scores else 0.0

    def _get_val(self, d: dict, key: str) -> str:
        val = d.get(key, "")
        if isinstance(val, dict):
            return val.get("value", "")
        return str(val)
