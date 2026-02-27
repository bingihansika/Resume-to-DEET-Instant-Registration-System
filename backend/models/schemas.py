# ============================================================
# backend/models/schemas.py
# Pydantic v2 schemas for request/response validation
# ============================================================

from __future__ import annotations
from typing import Any, Optional
from pydantic import BaseModel, EmailStr, Field
from datetime import datetime


# ---- Sub-schemas ----

class EducationEntry(BaseModel):
    degree: str = ""
    field_of_study: str = ""
    institution: str = ""
    year_start: Optional[str] = None
    year_end: Optional[str] = None
    grade: Optional[str] = None
    confidence: float = 0.0


class ExperienceEntry(BaseModel):
    company: str = ""
    role: str = ""
    location: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    duration_months: Optional[int] = None
    description: Optional[str] = None
    confidence: float = 0.0


class SkillEntry(BaseModel):
    name: str
    category: str = "general"     # technical | soft | domain | tool
    proficiency: Optional[str] = None
    confidence: float = 0.0


class CertificationEntry(BaseModel):
    name: str = ""
    issuer: Optional[str] = None
    year: Optional[str] = None
    confidence: float = 0.0


class ProjectEntry(BaseModel):
    title: str = ""
    description: Optional[str] = None
    technologies: list[str] = []
    confidence: float = 0.0


class PersonalInfo(BaseModel):
    full_name: str = ""
    email: str = ""
    phone: str = ""
    address: str = ""
    date_of_birth: str = ""
    gender: str = ""
    nationality: str = ""
    linkedin: str = ""
    github: str = ""
    website: str = ""


class ConfidenceScores(BaseModel):
    full_name: float = 0.0
    email: float = 0.0
    phone: float = 0.0
    address: float = 0.0
    date_of_birth: float = 0.0
    gender: float = 0.0
    education: float = 0.0
    experience: float = 0.0
    skills: float = 0.0
    certifications: float = 0.0


# ---- Main Extracted Resume Schema ----

class ExtractedResumeData(BaseModel):
    """Core data structure produced by NLP pipeline."""
    personal_info: PersonalInfo = Field(default_factory=PersonalInfo)
    education: list[EducationEntry] = []
    experience: list[ExperienceEntry] = []
    skills: list[SkillEntry] = []
    certifications: list[CertificationEntry] = []
    languages: list[str] = []
    projects: list[ProjectEntry] = []

    # AI metadata
    resume_type: str = "Unknown"        # Fresher | Experienced
    total_experience_years: float = 0.0
    skill_categories: dict[str, list[str]] = {}
    confidence_scores: ConfidenceScores = Field(default_factory=ConfidenceScores)
    needs_review: bool = False
    review_fields: list[str] = []
    is_duplicate: bool = False
    duplicate_profile_id: Optional[int] = None


# ---- API Request/Response Schemas ----

class UploadResponse(BaseModel):
    """Response after resume upload and extraction."""
    success: bool
    profile_id: int
    extracted_data: ExtractedResumeData
    extraction_time_ms: int
    message: str = ""


class EditAndSubmitRequest(BaseModel):
    """User edits form then submits — sends full profile."""
    profile_id: int
    edited_data: ExtractedResumeData
    is_edited: bool = True


class DEETFormPayload(BaseModel):
    """Mapped DEET registration form structure."""
    # Personal
    registration_type: str = "JOBSEEKER"
    applicant_name: str
    email_address: str
    mobile_number: str
    residential_address: str
    date_of_birth: str
    gender: str
    nationality: str

    # Qualifications
    highest_education_level: str
    institution_name: str
    year_completed: str
    field_of_study: str

    # Employment
    current_status: str        # Unemployed | Employed | Underemployed
    years_of_experience: float
    primary_occupation: str
    skills_summary: str

    # Additional
    languages_spoken: str
    certifications: str
    has_disabilities: bool = False
    emergency_contact: str = ""
    consent_data_sharing: bool = True
    submission_date: str


class DEETSubmissionResponse(BaseModel):
    """Response from DEET submission endpoint."""
    success: bool
    reference_number: str
    message: str
    submitted_at: str


class EvaluationResult(BaseModel):
    """Evaluation metrics for a single field."""
    field: str
    precision: float
    recall: float
    f1_score: float
    accuracy: float
    sample_count: int


class EvaluationReport(BaseModel):
    """Full evaluation report across all fields."""
    overall_precision: float
    overall_recall: float
    overall_f1: float
    overall_accuracy: float
    field_results: list[EvaluationResult]
    evaluated_at: str


class DuplicateCheckResult(BaseModel):
    is_duplicate: bool
    similarity_score: float
    duplicate_profile_id: Optional[int] = None
    matched_fields: list[str] = []
