# ============================================================
# backend/core/deet_mapper.py
# Maps structured extracted data → DEET registration form format
# ============================================================

from datetime import datetime
from loguru import logger


class DEETFormMapper:
    """
    Transforms extracted resume JSON into the DEET registration form payload.
    Handles field mapping, format normalization, and validation.
    """

    # Education level mapping
    EDUCATION_LEVEL_MAP = {
        "phd": "Doctorate",
        "ph.d": "Doctorate",
        "master": "Masters Degree",
        "mba": "Masters Degree",
        "msc": "Masters Degree",
        "m.tech": "Masters Degree",
        "m.e": "Masters Degree",
        "bachelor": "Bachelors Degree",
        "b.tech": "Bachelors Degree",
        "b.e": "Bachelors Degree",
        "bsc": "Bachelors Degree",
        "b.sc": "Bachelors Degree",
        "b.com": "Bachelors Degree",
        "ba": "Bachelors Degree",
        "diploma": "Diploma/Certificate",
        "hsc": "Senior Secondary (12th)",
        "12th": "Senior Secondary (12th)",
        "ssc": "Secondary (10th)",
        "10th": "Secondary (10th)",
    }

    def map_to_deet(self, extracted_data: dict, total_experience_years: float = 0.0) -> dict:
        """
        Convert extracted resume data to DEET registration format.

        Args:
            extracted_data: Structured data from NLP pipeline.
            total_experience_years: Calculated from experience entries.

        Returns:
            DEET-formatted registration dict.
        """
        personal = extracted_data.get("personal_info", {})
        education = extracted_data.get("education", [])
        experience = extracted_data.get("experience", [])
        skills = extracted_data.get("skills", [])
        certifications = extracted_data.get("certifications", [])
        languages = extracted_data.get("languages", [])

        # Best education entry = highest degree
        best_edu = self._get_highest_education(education)

        # Primary occupation = most recent job title
        primary_occupation = ""
        if experience:
            # Sort by end date (most recent first)
            primary_occupation = experience[0].get("role", "")

        # Skills summary (top 10 technical)
        tech_skills = [
            s["name"] for s in skills
            if s.get("category") == "technical"
        ][:10]
        skills_summary = ", ".join(tech_skills) if tech_skills else "General"

        # Employment status
        current_status = self._determine_employment_status(experience)

        payload = {
            # --- Section 1: Personal Information ---
            "registration_type": "JOBSEEKER",
            "applicant_name": self._get_val(personal, "full_name"),
            "email_address": self._get_val(personal, "email"),
            "mobile_number": self._get_val(personal, "phone"),
            "residential_address": self._get_val(personal, "address"),
            "date_of_birth": self._get_val(personal, "date_of_birth"),
            "gender": self._get_val(personal, "gender"),
            "nationality": self._get_val(personal, "nationality") or "Filipino",

            # --- Section 2: Educational Background ---
            "highest_education_level": self._map_education_level(best_edu.get("degree", "")),
            "institution_name": best_edu.get("institution", ""),
            "year_completed": best_edu.get("year_end", ""),
            "field_of_study": best_edu.get("field_of_study", ""),
            "other_training": self._format_certifications(certifications),

            # --- Section 3: Employment Details ---
            "current_employment_status": current_status,
            "years_of_experience": round(total_experience_years, 1),
            "primary_occupation": primary_occupation,
            "preferred_occupation": primary_occupation,
            "skills_summary": skills_summary,
            "work_history": self._format_work_history(experience),

            # --- Section 4: Other Information ---
            "languages_spoken": ", ".join(languages) if languages else "English",
            "certifications": ", ".join(c.get("name", "") for c in certifications),
            "has_disabilities": False,
            "preferred_work_location": self._get_val(personal, "address"),
            "willing_to_relocate": False,
            "preferred_work_arrangement": "Full-Time",
            "emergency_contact_name": "",
            "emergency_contact_number": "",

            # --- Section 5: Consent & Declaration ---
            "consent_data_sharing": True,
            "consent_background_check": True,
            "declaration_true_correct": True,
            "submission_date": datetime.now().strftime("%Y-%m-%d"),
            "signature_date": datetime.now().strftime("%Y-%m-%d"),
        }

        logger.info(f"DEET payload mapped for: {payload['applicant_name']}")
        return payload

    # ------------------------------------------------------------------
    # Helper Methods
    # ------------------------------------------------------------------

    def _get_val(self, d: dict, key: str) -> str:
        val = d.get(key, "")
        if isinstance(val, dict):
            return val.get("value", "")
        return str(val) if val else ""

    def _get_highest_education(self, education_list: list) -> dict:
        """Return the education entry with the highest academic level."""
        if not education_list:
            return {}
        rank_order = ["phd", "ph.d", "master", "mba", "m.tech", "msc",
                       "bachelor", "b.tech", "bsc", "diploma", "hsc", "ssc"]
        for target in rank_order:
            for edu in education_list:
                if target in edu.get("degree", "").lower():
                    return edu
        return education_list[0]

    def _map_education_level(self, degree: str) -> str:
        """Map raw degree string to DEET education level."""
        degree_lower = degree.lower()
        for key, value in self.EDUCATION_LEVEL_MAP.items():
            if key in degree_lower:
                return value
        return "Others"

    def _determine_employment_status(self, experience: list) -> str:
        """Infer current employment status from experience data."""
        if not experience:
            return "Unemployed"
        latest = experience[0]
        end_date = latest.get("end_date", "").lower()
        if end_date in ("present", "current", "now", ""):
            return "Employed"
        return "Unemployed"

    def _format_work_history(self, experience: list) -> list[dict]:
        """Format experience entries for DEET work history section."""
        history = []
        for exp in experience[:5]:  # DEET typically shows last 5 jobs
            history.append({
                "employer_name": exp.get("company", ""),
                "position": exp.get("role", ""),
                "employment_type": "Full-Time",
                "date_from": exp.get("start_date", ""),
                "date_to": exp.get("end_date", ""),
                "duties": exp.get("description", "")[:200],
            })
        return history

    def _format_certifications(self, certs: list) -> str:
        if not certs:
            return ""
        return "; ".join(c.get("name", "") for c in certs[:5])
