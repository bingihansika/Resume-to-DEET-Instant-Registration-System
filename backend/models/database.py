# ============================================================
# backend/models/database.py
# SQLAlchemy models + schema for Resume-to-DEET System
# ============================================================

from datetime import datetime
from typing import Optional
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Text,
    DateTime, Boolean, ForeignKey, JSON
)
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker
from sqlalchemy.sql import func
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import settings


# --------------- Base ---------------
class Base(DeclarativeBase):
    pass


# --------------- JobSeeker Profile ---------------
class JobSeekerProfile(Base):
    """
    Stores the structured jobseeker data extracted from resume.
    Maps 1:1 to a DEET registration.
    """
    __tablename__ = "jobseeker_profiles"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Personal Info
    full_name = Column(String(200))
    email = Column(String(200), index=True)
    phone = Column(String(50))
    address = Column(Text)
    date_of_birth = Column(String(20))
    gender = Column(String(20))
    nationality = Column(String(100))

    # Structured JSON fields
    education = Column(JSON)        # List of education records
    experience = Column(JSON)       # List of work experience records
    skills = Column(JSON)           # Technical + soft skills
    certifications = Column(JSON)   # Certifications
    languages = Column(JSON)        # Languages
    projects = Column(JSON)         # Projects

    # AI Metadata
    resume_type = Column(String(50))        # "Fresher" | "Experienced"
    confidence_scores = Column(JSON)        # Per-field confidence
    skill_categories = Column(JSON)         # ML-clustered skill categories
    total_experience_years = Column(Float)  # Auto-calculated

    # Status
    is_duplicate = Column(Boolean, default=False)
    duplicate_of_id = Column(Integer, ForeignKey("jobseeker_profiles.id"), nullable=True)
    needs_review = Column(Boolean, default=False)   # Low confidence fields
    review_fields = Column(JSON)                    # Which fields need review

    # Relationships
    resume = relationship("ResumeUpload", back_populates="profile", uselist=False)
    deet_submission = relationship("DEETSubmission", back_populates="profile", uselist=False)


# --------------- Resume Upload ---------------
class ResumeUpload(Base):
    """
    Tracks uploaded resume files.
    """
    __tablename__ = "resume_uploads"

    id = Column(Integer, primary_key=True, index=True)
    profile_id = Column(Integer, ForeignKey("jobseeker_profiles.id"))
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    filename = Column(String(500))
    file_path = Column(String(1000))
    file_type = Column(String(20))   # pdf | docx | image
    file_size_kb = Column(Float)

    raw_text = Column(Text)          # Extracted raw text
    ocr_used = Column(Boolean, default=False)
    extraction_time_ms = Column(Integer)

    # Relationships
    profile = relationship("JobSeekerProfile", back_populates="resume")


# --------------- DEET Submission ---------------
class DEETSubmission(Base):
    """
    Records DEET form submission attempts and results.
    """
    __tablename__ = "deet_submissions"

    id = Column(Integer, primary_key=True, index=True)
    profile_id = Column(Integer, ForeignKey("jobseeker_profiles.id"))
    submitted_at = Column(DateTime(timezone=True), server_default=func.now())

    deet_reference_number = Column(String(100))     # DEET's assigned ref
    submission_payload = Column(JSON)               # What was sent
    submission_status = Column(String(50))          # success | failed | pending
    response_message = Column(Text)
    is_edited_before_submit = Column(Boolean, default=False)

    # Relationships
    profile = relationship("JobSeekerProfile", back_populates="deet_submission")


# --------------- Evaluation Record ---------------
class EvaluationRecord(Base):
    """
    Stores accuracy evaluation results for model performance tracking.
    """
    __tablename__ = "evaluation_records"

    id = Column(Integer, primary_key=True, index=True)
    evaluated_at = Column(DateTime(timezone=True), server_default=func.now())

    resume_filename = Column(String(500))
    field_name = Column(String(100))
    extracted_value = Column(Text)
    ground_truth_value = Column(Text)
    is_correct = Column(Boolean)
    confidence_score = Column(Float)

    precision = Column(Float)
    recall = Column(Float)
    f1_score = Column(Float)


# --------------- DB Engine & Session ---------------
engine = create_engine(
    settings.DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in settings.DATABASE_URL else {}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def create_tables():
    """Create all tables."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Dependency for FastAPI route injection."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
