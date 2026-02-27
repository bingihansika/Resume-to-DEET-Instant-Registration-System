# ============================================================
# tests/test_pipeline.py
# Unit tests for the Resume-to-DEET extraction pipeline
# ============================================================

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


# ---- Test NLP Extractor ----

class TestNLPExtractor:
    """Unit tests for rule-based extraction logic."""

    def setup_method(self):
        from core.nlp_extractor import NLPExtractor
        self.extractor = NLPExtractor()

    def test_extract_email(self):
        text = "Contact me at priya.sharma@gmail.com for queries."
        email, conf = self.extractor._extract_email(text)
        assert email == "priya.sharma@gmail.com"
        assert conf > 0.9

    def test_extract_email_missing(self):
        text = "No email here at all."
        email, conf = self.extractor._extract_email(text)
        assert email == ""
        assert conf == 0.0

    def test_extract_phone_indian(self):
        text = "Phone: +91-9876543210"
        phone, conf = self.extractor._extract_phone(text)
        assert "9876543210" in phone
        assert conf > 0.9

    def test_extract_gender(self):
        text = "Gender: Female"
        gender, conf = self.extractor._extract_gender(text)
        assert gender == "Female"

    def test_extract_linkedin(self):
        text = "Find me at linkedin.com/in/priya-sharma-dev"
        url, conf = self.extractor._extract_linkedin(text)
        assert "priya-sharma-dev" in url

    def test_extract_year(self):
        assert self.extractor._extract_year("Graduated 2021") == "2021"
        assert self.extractor._extract_year("No year here") == ""

    def test_extract_grade(self):
        text = "CGPA: 8.7/10"
        grade = self.extractor._extract_grade(text)
        assert "8.7" in grade or "cgpa" in grade.lower()

    def test_extract_skills_finds_python(self):
        text = "I am proficient in Python, JavaScript, and AWS."
        skills = self.extractor._extract_skills("", text)
        skill_names = [s["name"].lower() for s in skills]
        assert "python" in skill_names

    def test_skill_categorization(self):
        text = "Skills: Python, React, PostgreSQL, Docker, Leadership"
        skills = self.extractor._extract_skills("", text)
        cats = {s["category"] for s in skills}
        assert "technical" in cats

    def test_section_detection(self):
        text = """John Doe
Education
B.Tech Computer Science
Work Experience
Software Engineer at Google"""
        sections = self.extractor._detect_sections(text)
        assert "education" in sections or "experience" in sections


# ---- Test AI Classifier ----

class TestAIClassifier:
    def setup_method(self):
        from core.ai_classifier import AIClassifier
        self.classifier = AIClassifier()

    def test_fresher_classification(self):
        data = {"experience": []}
        label, conf = self.classifier.classify_resume_type(data)
        assert label == "Fresher"
        assert conf > 0.6

    def test_experienced_classification(self):
        data = {"experience": [{"duration_months": 36}]}
        label, conf = self.classifier.classify_resume_type(data)
        assert label in ("Experienced", "Senior")

    def test_total_experience_calculation(self):
        experience = [
            {"duration_months": 24},
            {"duration_months": 12},
            {"duration_months": 6},
        ]
        total = self.classifier.calculate_total_experience(experience)
        assert total == 42

    def test_skill_categorization(self):
        skills = [
            {"name": "Python", "category": "technical", "sub_category": "programming"},
            {"name": "Leadership", "category": "soft", "sub_category": "interpersonal"},
        ]
        cats = self.classifier.categorize_skills(skills)
        assert "Programming Languages" in cats
        assert "Soft Skills" in cats

    def test_review_fields_identification(self):
        scores = {"full_name": 0.9, "email": 0.3, "phone": 0.8, "address": 0.4}
        review = self.classifier.identify_review_fields(scores, threshold=0.75)
        assert "email" in review
        assert "address" in review
        assert "full_name" not in review


# ---- Test DEET Mapper ----

class TestDEETMapper:
    def setup_method(self):
        from core.deet_mapper import DEETFormMapper
        self.mapper = DEETFormMapper()

    def test_basic_mapping(self):
        data = {
            "personal_info": {
                "full_name": {"value": "John Doe"},
                "email": {"value": "john@test.com"},
                "phone": {"value": "+1234567890"},
                "address": {"value": "123 Main St"},
                "date_of_birth": {"value": "1995-01-15"},
                "gender": {"value": "Male"},
                "nationality": {"value": ""},
            },
            "education": [{"degree": "B.Tech", "institution": "MIT", "field_of_study": "CS", "year_end": "2017"}],
            "experience": [],
            "skills": [{"name": "Python", "category": "technical"}],
            "certifications": [],
            "languages": ["English"],
        }
        payload = self.mapper.map_to_deet(data, 3.5)
        assert payload["applicant_name"] == "John Doe"
        assert payload["email_address"] == "john@test.com"
        assert payload["registration_type"] == "JOBSEEKER"
        assert payload["years_of_experience"] == 3.5
        assert payload["highest_education_level"] == "Bachelors Degree"

    def test_education_level_mapping(self):
        assert self.mapper._map_education_level("B.Tech") == "Bachelors Degree"
        assert self.mapper._map_education_level("PhD") == "Doctorate"
        assert self.mapper._map_education_level("MBA") == "Masters Degree"
        assert self.mapper._map_education_level("Diploma") == "Diploma/Certificate"


# ---- Test Evaluator ----

class TestEvaluator:
    def setup_method(self):
        from core.evaluator import ResumeEvaluator
        self.evaluator = ResumeEvaluator()

    def test_perfect_match(self):
        extracted = {"personal_info": {"full_name": "John Doe", "email": "john@test.com"}}
        truth = {"personal_info": {"full_name": "John Doe", "email": "john@test.com"}}
        report = self.evaluator.evaluate(extracted, truth)
        assert report["overall_f1"] > 0.9

    def test_empty_extraction(self):
        extracted = {"personal_info": {}}
        truth = {"personal_info": {"full_name": "John", "email": "j@test.com"}}
        report = self.evaluator.evaluate(extracted, truth)
        assert report["overall_recall"] < 0.5

    def test_text_field_token_overlap(self):
        result = self.evaluator._evaluate_text_field("john doe developer", "john doe software developer")
        assert result["precision"] > 0.5
        assert result["recall"] > 0.5

    def test_list_field_set_overlap(self):
        result = self.evaluator._evaluate_list_field(
            ["Python", "React", "SQL"],
            ["Python", "React", "JavaScript", "SQL"]
        )
        assert result["precision"] == 1.0   # All predicted are correct
        assert result["recall"] == 0.75     # 3 of 4 truth found


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
