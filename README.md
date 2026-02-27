# 🤖 Resume-to-DEET Instant Registration System

> **AI-powered resume parsing + automatic DEET jobseeker registration form filling — from upload to submission in seconds.**

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green) ![spaCy](https://img.shields.io/badge/spaCy-3.7-orange) ![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow) ![License](https://img.shields.io/badge/License-MIT-purple)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [API Endpoints](#api-endpoints)
- [Data Flow Diagram](#data-flow-diagram)
- [Database Schema](#database-schema)
- [Setup Instructions](#setup-instructions)
- [Evaluation](#evaluation)
- [Advanced AI Features](#advanced-ai-features)
- [Scalability](#scalability)
- [Future Improvements](#future-improvements)

---

## Overview

The Resume-to-DEET system automates jobseeker registration by:
1. **Accepting** resume uploads (PDF, DOCX, scanned images)
2. **Extracting** structured data using a hybrid AI/NLP pipeline
3. **Classifying** the resume and scoring confidence per field
4. **Mapping** extracted data to DEET registration format
5. **Presenting** an editable preview before final submission

### Key Features
- ✅ Multi-format resume parsing (PDF native + OCR fallback, DOCX, images)
- ✅ Hybrid NLP: spaCy NER + BERT + rule-based regex
- ✅ Per-field confidence scoring with manual review flagging
- ✅ Resume type classification (Fresher / Experienced / Senior / Executive)
- ✅ ML-based skill categorization
- ✅ Duplicate profile detection via sentence-transformer embeddings
- ✅ Interactive edit-before-submit UI
- ✅ DEET form auto-mapping and simulated submission
- ✅ Accuracy evaluation (Precision / Recall / F1)
- ✅ SQLite/PostgreSQL support

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        FRONTEND (HTML + JS)                      │
│   Upload → Preview & Edit → DEET Form → Submit → Confirmation   │
└────────────────────────────┬────────────────────────────────────┘
                             │ HTTP (REST API)
┌────────────────────────────▼────────────────────────────────────┐
│                      FastAPI Backend                             │
│                                                                  │
│  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────┐   │
│  │  Document   │  │ NLP          │  │  AI Classifier       │   │
│  │  Parser     │→ │  Extractor   │→ │  - Type detection    │   │
│  │  PDF/DOCX/  │  │  spaCy NER   │  │  - Skill clustering  │   │
│  │  Image+OCR  │  │  BERT NER    │  │  - Duplicate detect  │   │
│  └─────────────┘  │  Regex rules │  │  - Confidence score  │   │
│                   └──────────────┘  └──────────────────────┘   │
│                                              │                   │
│                   ┌──────────────────────────▼───────────────┐  │
│                   │         DEET Form Mapper                  │  │
│                   │  extracted JSON → DEET registration       │  │
│                   └──────────────────────────────────────────┘  │
└─────────────────────────────────────────────┬───────────────────┘
                                              │
┌─────────────────────────────────────────────▼───────────────────┐
│                     Database (SQLite / PostgreSQL)               │
│   jobseeker_profiles | resume_uploads | deet_submissions         │
│   evaluation_records                                             │
└─────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
resume_deet_system/
│
├── backend/
│   ├── api/
│   │   └── main.py              # FastAPI app + all routes
│   ├── core/
│   │   ├── pipeline.py          # Master orchestrator
│   │   ├── document_parser.py   # PDF/DOCX/Image → text
│   │   ├── nlp_extractor.py     # spaCy + BERT + regex extraction
│   │   ├── ai_classifier.py     # Classification + embeddings
│   │   ├── deet_mapper.py       # JSON → DEET form mapping
│   │   └── evaluator.py         # Precision/Recall/F1
│   ├── models/
│   │   ├── database.py          # SQLAlchemy ORM models
│   │   └── schemas.py           # Pydantic v2 schemas
│   └── config.py                # Central config (pydantic-settings)
│
├── frontend/
│   └── index.html               # Full SPA (HTML + Bootstrap + JS)
│
├── data/
│   ├── sample_resumes/          # Test resumes + ground truth JSON
│   └── uploads/                 # Runtime uploads directory
│
├── scripts/
│   └── evaluate.py              # CLI evaluation script
│
├── tests/                       # pytest test files
├── logs/                        # Application logs
├── requirements.txt
├── .env.example
└── README.md
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Backend | FastAPI | REST API framework |
| NLP | spaCy 3.7 (en_core_web_lg) | Named Entity Recognition |
| NLP | HuggingFace BERT (dslim/bert-base-NER) | Enhanced NER |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Duplicate detection |
| OCR | Tesseract + pdf2image + Pillow | Scanned document parsing |
| Doc Parsing | pdfplumber + python-docx | Native text extraction |
| Database | SQLAlchemy + SQLite/PostgreSQL | Data persistence |
| Frontend | HTML5 + Bootstrap 5 + Vanilla JS | User interface |
| Logging | Loguru | Structured logging |
| Config | pydantic-settings | Environment management |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/resume/upload` | Upload resume & run full AI pipeline |
| `GET` | `/api/v1/profile/{id}` | Get extracted jobseeker profile |
| `PUT` | `/api/v1/profile/{id}` | Update profile (user edits) |
| `GET` | `/api/v1/profiles` | List all profiles (paginated) |
| `POST` | `/api/v1/deet/preview/{id}` | Get DEET form preview for profile |
| `POST` | `/api/v1/deet/submit` | Submit profile to DEET |
| `POST` | `/api/v1/evaluate` | Evaluate extraction vs ground truth |
| `GET` | `/api/v1/analytics/summary` | Dashboard statistics |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Interactive API documentation |

---

## Data Flow Diagram

```
User uploads resume (PDF/DOCX/Image)
        │
        ▼
[DocumentParser]
├── PDF → pdfplumber (native text)
│         └── if sparse → pdf2image → Tesseract OCR
├── DOCX → python-docx paragraphs + tables
└── Image → Pillow grayscale → Tesseract OCR
        │
        ▼ Clean text
[NLPExtractor] — Hybrid pipeline
├── _detect_sections() — Header-based text segmentation
├── _run_spacy_ner() — spaCy NER entities
├── _run_bert_ner() — BERT NER pipeline
├── _extract_personal_info() — email/phone/name/DOB regex + NER
├── _extract_education() — degree keyword matching
├── _extract_experience() — date range detection + ORG NER
├── _extract_skills() — taxonomy keyword matching
├── _extract_certifications() — pattern matching
└── _extract_languages() — known language list matching
        │
        ▼ Extracted dict with confidence scores
[AIClassifier]
├── classify_resume_type() — Fresher/Experienced/Senior
├── calculate_total_experience() — sum duration_months
├── categorize_skills() — ML taxonomy clustering
├── generate_profile_embedding() — sentence-transformer vector
└── check_duplicate() — cosine similarity vs existing profiles
        │
        ▼ Enriched profile
[DEETFormMapper]
└── map_to_deet() — field mapping + format normalization
        │
        ▼ DEET payload
[Database] — Store profile + resume metadata
        │
        ▼ API Response
[Frontend] — Preview, edit, submit
```

---

## Database Schema

```sql
jobseeker_profiles
├── id (PK)
├── full_name, email, phone, address
├── date_of_birth, gender, nationality
├── education (JSON array)
├── experience (JSON array)
├── skills (JSON array)
├── certifications (JSON array)
├── languages (JSON array)
├── projects (JSON array)
├── resume_type, confidence_scores (JSON)
├── skill_categories (JSON)
├── total_experience_years
├── is_duplicate, duplicate_of_id (FK self)
├── needs_review, review_fields (JSON)
└── created_at, updated_at

resume_uploads
├── id (PK)
├── profile_id (FK → jobseeker_profiles)
├── filename, file_path, file_type, file_size_kb
├── ocr_used, extraction_time_ms
└── created_at

deet_submissions
├── id (PK)
├── profile_id (FK → jobseeker_profiles)
├── deet_reference_number
├── submission_payload (JSON)
├── submission_status, response_message
├── is_edited_before_submit
└── submitted_at

evaluation_records
├── id (PK)
├── resume_filename, field_name
├── extracted_value, ground_truth_value
├── is_correct, confidence_score
├── precision, recall, f1_score
└── evaluated_at
```

---

## Setup Instructions

### Prerequisites
- Python 3.10+
- Tesseract OCR installed (`sudo apt install tesseract-ocr` or brew/choco)
- Poppler utilities (`sudo apt install poppler-utils`)

### 1. Clone & Install

```bash
git clone https://github.com/yourorg/resume-deet-system.git
cd resume-deet-system

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Download NLP Models

```bash
# spaCy (required)
python -m spacy download en_core_web_lg

# HuggingFace BERT NER — auto-downloads on first run
# sentence-transformers — auto-downloads on first run
```

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env with your settings (DB, API keys, etc.)
```

### 4. Run the Application

```bash
cd backend/api
python main.py
# OR
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open the App

- Frontend: http://localhost:8000
- API Docs: http://localhost:8000/docs

---

## Evaluation

### Run Demo Evaluation

```bash
cd resume_deet_system
python scripts/evaluate.py --demo
```

### Evaluate Your Own Resume

```bash
python scripts/evaluate.py \
  --resume data/sample_resumes/your_resume.pdf \
  --truth data/sample_resumes/your_ground_truth.json
```

### Ground Truth JSON Format

```json
{
  "personal_info": {
    "full_name": "John Doe",
    "email": "john@example.com",
    "phone": "+1-555-0100"
  },
  "education": [{"degree": "B.Tech", "institution": "MIT"}],
  "skills": [{"name": "Python", "category": "technical"}]
}
```

---

## Advanced AI Features

### Resume Classification
- Uses rule-based heuristics on total experience months
- Signal keywords: "intern", "led", "managed", "director"
- Categories: Fresher < 18 months | Experienced 18m–5y | Senior 5–10y | Executive 10y+

### Skill Categorization
- 6-category taxonomy: Programming, Web, Database, Cloud/DevOps, AI/ML, Tools
- Pattern-matched against 100+ curated skill keywords
- Extensible via `TECHNICAL_SKILLS` dict in `nlp_extractor.py`

### Duplicate Detection
- Sentence-transformer (all-MiniLM-L6-v2) generates 384-dim embedding
- Profile text: name + email + phone + top skills + institutions + companies
- Cosine similarity threshold: 0.85 (configurable in `.env`)

### Confidence Scoring
- Per-field scores from 0.0 to 1.0
- Sources: regex match (0.95+), NER (0.70-0.92), heuristic (0.65-0.80)
- Fields below threshold (default 0.75) → flagged for manual review

---

## Scalability Discussion

### Current Architecture (Single Server)
Suitable for: ~100 resumes/day, single-node deployment.

### Horizontal Scaling Path

```
[Load Balancer (Nginx)]
       │
 ┌─────┴─────┐
 │    App    │ × N workers (Gunicorn/uvicorn)
 └─────┬─────┘
       │
[Message Queue (Redis/RabbitMQ)]  ← Heavy NLP jobs
       │
[Worker Pods] (Celery workers running NLP pipeline)
       │
[Database] (PostgreSQL + PgBouncer connection pool)
       │
[Vector DB] (Pinecone/Weaviate for embeddings at scale)
       │
[Object Storage] (S3/MinIO for resume files)
```

### Model Serving
- Serve BERT/spaCy models via Triton Inference Server or TorchServe
- Cache models in-memory, auto-reload on OOM
- Use ONNX export for 2–4x inference speedup

### Caching
- Redis for extraction results (TTL: 24h)
- CDN for static frontend assets

---

## Future Improvements

1. **Custom NER Training** — Fine-tune spaCy/BERT on annotated resume dataset for domain-specific entities (e.g., Filipino company names, local universities)

2. **LLM Integration** — Use GPT-4/Claude API for ambiguous field extraction and free-form section understanding

3. **Multi-Language Support** — Add Filipino/Tagalog OCR and NLP models for local resumes

4. **Resume Quality Scoring** — AI-powered resume quality score with improvement suggestions

5. **Skill Gap Analysis** — Compare skills against job market demand using live job board API

6. **Automated Testing** — Expand pytest coverage to 80%+, add contract tests for DEET API

7. **Real DEET API** — Replace simulation with actual DEET API integration once credentials provided

8. **Mobile App** — React Native app with camera-based resume capture + OCR

9. **Batch Processing** — Support CSV/ZIP batch upload for bulk registration drives

10. **Dashboard Analytics** — Skills heatmap, geographic distribution, registration funnel

11. **Model Monitoring** — Track extraction accuracy drift over time; auto-retrain triggers

12. **Data Anonymization** — PII masking in logs; GDPR-compliant data retention policies

---

## License

MIT License — See LICENSE file for details.

---

*Built with ❤️ as a production-level AI demonstration project.*
