# ============================================================
# backend/api/main.py
# FastAPI application with all endpoints
# ============================================================

import os
import sys
import json
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from sqlalchemy.orm import Session
from loguru import logger
from datetime import datetime

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from models.database import (
    create_tables, get_db,
    JobSeekerProfile, ResumeUpload, DEETSubmission
)
from core.pipeline import ResumeProcessingPipeline

# ---- App Init ----
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-powered resume parsing and DEET jobseeker registration system.",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS (allow all origins in dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create DB tables on startup
create_tables()

# Initialize pipeline (lazy - models load on first use)
pipeline = ResumeProcessingPipeline()

# ============================================================
# UTILITY
# ============================================================

def validate_file_extension(filename: str):
    ext = Path(filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type '{ext}' not supported. Allowed: {settings.ALLOWED_EXTENSIONS}"
        )
    return ext.lstrip(".")


def save_upload(file: UploadFile) -> Path:
    """Save uploaded file to upload directory with unique name."""
    ext = Path(file.filename).suffix
    unique_name = f"{uuid.uuid4()}{ext}"
    dest_path = settings.UPLOAD_DIR / unique_name
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with dest_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    logger.info(f"Saved upload: {dest_path}")
    return dest_path


def get_existing_profile_embeddings(db: Session) -> list:
    """Load all profile embeddings for duplicate checking."""
    profiles = db.query(JobSeekerProfile).filter(
        JobSeekerProfile.is_duplicate == False
    ).all()
    result = []
    for p in profiles:
        # embeddings stored as JSON in a notes field (simplified for SQLite)
        result.append({"profile_id": p.id, "embedding": []})  # Production: store embeddings in vector DB
    return result


# ============================================================
# ROUTES
# ============================================================

@app.get("/", response_class=HTMLResponse, tags=["Root"])
async def root():
    """Serve the frontend HTML - tries multiple relative paths for robustness."""
    # Resolve __file__ to absolute to avoid cwd issues
    this_file = Path(__file__).resolve()
    
    # Try different levels up to find the frontend folder
    candidates = [
        this_file.parent.parent.parent / "frontend" / "index.html",  # project/backend/api -> project
        this_file.parent.parent / "frontend" / "index.html",         # project/backend -> project
        Path.cwd().parent.parent / "frontend" / "index.html",        # cwd-based fallback
        Path.cwd().parent / "frontend" / "index.html",
        Path.cwd() / "frontend" / "index.html",
    ]
    
    for frontend_path in candidates:
        if frontend_path.exists():
            return FileResponse(str(frontend_path))
    
    # Show debug info so user knows where to put the file
    tried = [str(c) for c in candidates]
    return HTMLResponse(f"""
    <html><body style='font-family:monospace;padding:30px;background:#111;color:#eee'>
    <h2 style='color:#00e5ff'>Resume-to-DEET API is Running ✓</h2>
    <p style='color:#aaa'>Frontend HTML not found. Tried these paths:</p>
    <ul>{''.join(f"<li style='color:#ff6b6b'>{p}</li>" for p in tried)}</ul>
    <p style='color:#aaa'>Place your <code style='color:#00e5ff'>index.html</code> in the <code style='color:#00e5ff'>frontend/</code> folder at the project root.</p>
    <p><a href='/docs' style='color:#00e5ff'>→ API Docs</a></p>
    </body></html>
    """)


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "timestamp": datetime.utcnow().isoformat(),
    }


# ============================================================
# RESUME UPLOAD & EXTRACTION
# ============================================================

@app.post("/api/v1/resume/upload", tags=["Resume"])
async def upload_and_extract(
    file: UploadFile = File(..., description="Resume file (PDF/DOCX/Image)"),
    db: Session = Depends(get_db),
):
    """
    **Upload a resume and run AI extraction.**

    Accepts: PDF, DOCX, DOC, PNG, JPG, JPEG, TIFF

    Returns extracted structured data + DEET form payload.
    """
    # Validate
    file_type = validate_file_extension(file.filename)
    file_size_kb = 0

    # Save file
    file_path = save_upload(file)
    file_size_kb = file_path.stat().st_size / 1024

    # Check size limit
    if file_size_kb > settings.MAX_FILE_SIZE_MB * 1024:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail="File too large.")

    try:
        # Get existing profiles for duplicate check
        existing_profiles = get_existing_profile_embeddings(db)

        # Run pipeline
        result = pipeline.process(str(file_path), existing_profiles)

        if not result.get("success"):
            raise HTTPException(status_code=422, detail=result.get("error", "Extraction failed"))

        # Save to database
        profile = JobSeekerProfile(
            full_name=result["personal_info"].get("full_name", ""),
            email=result["personal_info"].get("email", ""),
            phone=result["personal_info"].get("phone", ""),
            address=result["personal_info"].get("address", ""),
            date_of_birth=result["personal_info"].get("date_of_birth", ""),
            gender=result["personal_info"].get("gender", ""),
            education=result["education"],
            experience=result["experience"],
            skills=result["skills"],
            certifications=result["certifications"],
            languages=result["languages"],
            projects=result["projects"],
            resume_type=result["resume_type"],
            confidence_scores=result["confidence_scores"],
            skill_categories=result["skill_categories"],
            total_experience_years=result["total_experience_years"],
            is_duplicate=result["is_duplicate"],
            duplicate_of_id=result.get("duplicate_profile_id"),
            needs_review=result["needs_review"],
            review_fields=result["review_fields"],
        )
        db.add(profile)
        db.flush()

        resume_record = ResumeUpload(
            profile_id=profile.id,
            filename=file.filename,
            file_path=str(file_path),
            file_type=file_type,
            file_size_kb=file_size_kb,
            raw_text=None,  # Don't store raw text in DB (large)
            ocr_used=result["ocr_used"],
            extraction_time_ms=result["extraction_time_ms"],
        )
        db.add(resume_record)
        db.commit()

        return {
            "success": True,
            "profile_id": profile.id,
            "extraction_time_ms": result["extraction_time_ms"],
            "ocr_used": result["ocr_used"],
            "resume_type": result["resume_type"],
            "total_experience_years": result["total_experience_years"],
            "needs_review": result["needs_review"],
            "review_fields": result["review_fields"],
            "is_duplicate": result["is_duplicate"],
            "duplicate_profile_id": result.get("duplicate_profile_id"),
            "extracted_data": {
                "personal_info": result["personal_info"],
                "education": result["education"],
                "experience": result["experience"],
                "skills": result["skills"],
                "certifications": result["certifications"],
                "languages": result["languages"],
                "projects": result["projects"],
                "skill_categories": result["skill_categories"],
                "confidence_scores": result["confidence_scores"],
            },
            "deet_payload": result["deet_payload"],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Pipeline error: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


# ============================================================
# PROFILE MANAGEMENT
# ============================================================

@app.get("/api/v1/profile/{profile_id}", tags=["Profile"])
async def get_profile(profile_id: int, db: Session = Depends(get_db)):
    """Get a specific jobseeker profile by ID."""
    profile = db.query(JobSeekerProfile).filter(JobSeekerProfile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found.")
    return {
        "id": profile.id,
        "full_name": profile.full_name,
        "email": profile.email,
        "phone": profile.phone,
        "address": profile.address,
        "resume_type": profile.resume_type,
        "total_experience_years": profile.total_experience_years,
        "education": profile.education,
        "experience": profile.experience,
        "skills": profile.skills,
        "confidence_scores": profile.confidence_scores,
        "needs_review": profile.needs_review,
        "review_fields": profile.review_fields,
        "is_duplicate": profile.is_duplicate,
        "created_at": str(profile.created_at),
    }


@app.put("/api/v1/profile/{profile_id}", tags=["Profile"])
async def update_profile(
    profile_id: int,
    update_data: dict,
    db: Session = Depends(get_db),
):
    """Update a profile with user-edited data (before DEET submission)."""
    profile = db.query(JobSeekerProfile).filter(JobSeekerProfile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found.")

    # Update allowed fields
    allowed = ["full_name", "email", "phone", "address", "date_of_birth",
               "gender", "education", "experience", "skills", "certifications"]
    for field in allowed:
        if field in update_data:
            setattr(profile, field, update_data[field])

    db.commit()
    return {"success": True, "message": "Profile updated.", "profile_id": profile_id}


@app.get("/api/v1/profiles", tags=["Profile"])
async def list_profiles(
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db),
):
    """List all jobseeker profiles."""
    profiles = db.query(JobSeekerProfile).offset(skip).limit(limit).all()
    return {
        "total": db.query(JobSeekerProfile).count(),
        "profiles": [
            {
                "id": p.id,
                "full_name": p.full_name,
                "email": p.email,
                "resume_type": p.resume_type,
                "needs_review": p.needs_review,
                "is_duplicate": p.is_duplicate,
                "created_at": str(p.created_at),
            }
            for p in profiles
        ],
    }


# ============================================================
# DEET FORM SUBMISSION
# ============================================================

@app.post("/api/v1/deet/preview/{profile_id}", tags=["DEET"])
async def get_deet_preview(profile_id: int, db: Session = Depends(get_db)):
    """Get the DEET-mapped form payload for a profile (for preview)."""
    profile = db.query(JobSeekerProfile).filter(JobSeekerProfile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found.")

    from core.deet_mapper import DEETFormMapper
    mapper = DEETFormMapper()
    deet_payload = mapper.map_to_deet(
        {
            "personal_info": {
                "full_name": profile.full_name,
                "email": profile.email,
                "phone": profile.phone,
                "address": profile.address,
                "date_of_birth": profile.date_of_birth,
                "gender": profile.gender,
                "nationality": profile.nationality or "",
            },
            "education": profile.education or [],
            "experience": profile.experience or [],
            "skills": profile.skills or [],
            "certifications": profile.certifications or [],
            "languages": profile.languages or [],
        },
        profile.total_experience_years or 0,
    )
    return {"profile_id": profile_id, "deet_payload": deet_payload}


@app.post("/api/v1/deet/submit", tags=["DEET"])
async def submit_to_deet(
    submission: dict,
    db: Session = Depends(get_db),
):
    """
    **Simulate DEET form submission.**
    In production: calls DEET's actual registration API endpoint.
    """
    profile_id = submission.get("profile_id")
    deet_payload = submission.get("deet_payload", {})
    is_edited = submission.get("is_edited", False)

    if not profile_id or not deet_payload:
        raise HTTPException(status_code=400, detail="profile_id and deet_payload required.")

    profile = db.query(JobSeekerProfile).filter(JobSeekerProfile.id == profile_id).first()
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found.")

    # Check for duplicate before submitting
    if profile.is_duplicate:
        return {
            "success": False,
            "reference_number": None,
            "message": "Duplicate profile detected. Please review before submitting.",
        }

    # Generate simulated DEET reference number
    import hashlib, time
    ref_hash = hashlib.md5(f"{profile_id}{time.time()}".encode()).hexdigest()[:8].upper()
    reference_number = f"DEET-{datetime.now().year}-{ref_hash}"

    # Save submission record
    submission_record = DEETSubmission(
        profile_id=profile_id,
        deet_reference_number=reference_number,
        submission_payload=deet_payload,
        submission_status="success",
        response_message="Registration submitted successfully (simulated).",
        is_edited_before_submit=is_edited,
    )
    db.add(submission_record)
    db.commit()

    logger.success(f"DEET submission: profile_id={profile_id} ref={reference_number}")

    return {
        "success": True,
        "reference_number": reference_number,
        "message": "Successfully registered with DEET. Reference number saved.",
        "submitted_at": datetime.utcnow().isoformat(),
    }


# ============================================================
# EVALUATION
# ============================================================

@app.post("/api/v1/evaluate", tags=["Evaluation"])
async def evaluate_extraction(
    extracted_file: UploadFile = File(...),
    ground_truth_file: UploadFile = File(...),
):
    """
    Evaluate extraction accuracy by comparing against ground truth JSON.
    Upload two JSON files: extracted output and ground truth.
    Returns Precision / Recall / F1 / Field-level accuracy.
    """
    import json, tempfile
    from core.evaluator import ResumeEvaluator

    try:
        extracted_data = json.loads(await extracted_file.read())
        truth_data = json.loads(await ground_truth_file.read())

        evaluator = ResumeEvaluator()
        report = evaluator.evaluate(extracted_data, truth_data)
        return report
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON files.")
    except Exception as e:
        logger.exception(e)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# ANALYTICS
# ============================================================

@app.get("/api/v1/analytics/summary", tags=["Analytics"])
async def get_analytics(db: Session = Depends(get_db)):
    """Dashboard summary statistics."""
    total = db.query(JobSeekerProfile).count()
    freshers = db.query(JobSeekerProfile).filter(JobSeekerProfile.resume_type == "Fresher").count()
    experienced = db.query(JobSeekerProfile).filter(JobSeekerProfile.resume_type == "Experienced").count()
    needs_review = db.query(JobSeekerProfile).filter(JobSeekerProfile.needs_review == True).count()
    duplicates = db.query(JobSeekerProfile).filter(JobSeekerProfile.is_duplicate == True).count()
    submitted = db.query(DEETSubmission).filter(DEETSubmission.submission_status == "success").count()

    return {
        "total_profiles": total,
        "freshers": freshers,
        "experienced": experienced,
        "needs_review": needs_review,
        "duplicates_detected": duplicates,
        "deet_submissions": submitted,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
