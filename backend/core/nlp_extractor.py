# ============================================================
# backend/core/nlp_extractor.py
# Core AI/NLP engine: extracts structured data from resume text.
# Uses hybrid approach: regex rules + spaCy NER + HuggingFace BERT
# ============================================================

import re
import json
import logging
from typing import Any, Optional
from datetime import datetime
from dateutil import parser as date_parser
from dateutil.relativedelta import relativedelta

from loguru import logger


class NLPExtractor:
    """
    Hybrid NLP extraction engine combining:
    1. Rule-based patterns (regex) - fast, high precision for structured fields
    2. spaCy NER - general entity recognition (names, orgs, locations)
    3. HuggingFace BERT NER - enhanced named entity recognition
    4. Keyword/section detection - section-aware parsing

    All methods return (value, confidence_score) tuples.
    """

    # ---- Section header patterns ----
    SECTION_PATTERNS = {
        "education":       r"(?i)(education|academic|qualification|degree|university|college|school)",
        "experience":      r"(?i)(experience|employment|work history|career|job|professional)",
        "skills":          r"(?i)(skill|technology|tech stack|competenc|proficienc|expertise|tools)",
        "certifications":  r"(?i)(certification|certificate|credential|license|accreditation)",
        "projects":        r"(?i)(project|portfolio|assignment|work sample)",
        "languages":       r"(?i)(language|linguistic)",
        "summary":         r"(?i)(summary|objective|profile|about me|overview|introduction)",
    }

    # ---- Words that are NOT person names (to avoid false positives) ----
    NAME_BLOCKLIST = {
        # APIs / Tools / Technologies
        "twilio", "api", "node", "node.js", "react", "angular", "vue", "python",
        "java", "javascript", "typescript", "aws", "azure", "gcp", "docker",
        "kubernetes", "github", "gitlab", "bitbucket", "mongodb", "mysql",
        "postgresql", "redis", "firebase", "flutter", "android", "ios",
        "swift", "kotlin", "django", "flask", "fastapi", "spring", "express",
        "tensorflow", "pytorch", "keras", "opencv", "pandas", "numpy",
        # Common resume section words
        "resume", "curriculum", "vitae", "objective", "summary", "profile",
        "education", "experience", "skills", "projects", "certifications",
        "references", "contact", "email", "phone", "address", "linkedin",
        "github", "website", "portfolio", "languages", "interests",
        # Generic words
        "software", "engineer", "developer", "manager", "intern", "senior",
        "junior", "lead", "head", "director", "analyst", "consultant",
        "specialist", "coordinator", "associate", "assistant", "officer",
        "institute", "university", "college", "school", "technology",
    }

    # ---- Common degree keywords ----
    DEGREE_KEYWORDS = [
        "bachelor", "b.tech", "b.e", "bsc", "b.sc", "b.com",
        "master", "m.tech", "msc", "m.sc", "mba", "m.e",
        "phd", "ph.d", "doctorate", "diploma", "associate", "hsc", "ssc",
        "10th", "12th", "sslc", "intermediate",
        # Keeping "ba" and "ma" removed — too short and cause false matches
    ]

    # Full degree names for better matching
    DEGREE_FULL_PATTERNS = [
        r"bachelor\s+of\s+[\w\s]+",
        r"b\.?\s*tech[\w\s.]*",
        r"b\.?\s*e\.?[\w\s.]*engineering",
        r"b\.?\s*sc[\w\s.]*",
        r"b\.?\s*com[\w\s.]*",
        r"master\s+of\s+[\w\s]+",
        r"m\.?\s*tech[\w\s.]*",
        r"m\.?\s*sc[\w\s.]*",
        r"m\.?\s*b\.?\s*a\.?",
        r"ph\.?\s*d[\w\s.]*",
        r"doctorate[\w\s.]*",
        r"diploma\s+in\s+[\w\s]+",
        r"higher\s+secondary",
        r"secondary\s+school",
        r"intermediate[\w\s.]*",
        r"10th|12th|sslc|hsc|ssc",
    ]

    # ---- Skill taxonomy ----
    TECHNICAL_SKILLS = {
        "programming": ["python", "java", "javascript", "c++", "c#", "ruby", "go", "rust",
                        "typescript", "php", "swift", "kotlin", "r", "scala", "matlab"],
        "web": ["html", "css", "react", "angular", "vue", "node.js", "django", "flask",
                "fastapi", "express", "spring", "laravel", "asp.net", "bootstrap", "tailwind"],
        "database": ["sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
                     "oracle", "sqlite", "dynamodb", "cassandra", "neo4j"],
        "cloud": ["aws", "azure", "gcp", "docker", "kubernetes", "terraform", "jenkins",
                  "ci/cd", "devops", "ansible", "helm", "microservices"],
        "ml_ai": ["machine learning", "deep learning", "nlp", "computer vision", "tensorflow",
                  "pytorch", "keras", "scikit-learn", "pandas", "numpy", "opencv",
                  "huggingface", "bert", "gpt", "llm", "data science"],
        "tools": ["git", "jira", "confluence", "figma", "postman", "linux", "bash",
                  "excel", "powerbi", "tableau", "photoshop", "illustrator"],
    }

    SOFT_SKILLS = [
        "communication", "leadership", "teamwork", "problem solving", "critical thinking",
        "time management", "adaptability", "creativity", "collaboration", "project management",
        "analytical", "presentation", "negotiation", "customer service", "mentoring",
    ]

    def __init__(self):
        self._spacy_nlp = None
        self._bert_ner = None
        self._bert_tokenizer = None
        self._models_loaded = False

    def _ensure_models_loaded(self):
        """Lazy load models on first use to save startup time."""
        if self._models_loaded:
            return

        # Load spaCy
        try:
            import spacy
            self._spacy_nlp = spacy.load("en_core_web_lg")
            logger.info("spaCy model loaded: en_core_web_lg")
        except Exception as e:
            logger.warning(f"spaCy model load failed: {e}. Trying sm fallback.")
            try:
                import spacy
                self._spacy_nlp = spacy.load("en_core_web_sm")
                logger.info("spaCy model loaded: en_core_web_sm (fallback)")
            except Exception as e2:
                logger.error(f"spaCy unavailable: {e2}")

        # Load BERT NER
        try:
            from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
            self._bert_tokenizer = AutoTokenizer.from_pretrained("dslim/bert-base-NER")
            _model = AutoModelForTokenClassification.from_pretrained("dslim/bert-base-NER")
            self._bert_ner = pipeline("ner", model=_model, tokenizer=self._bert_tokenizer,
                                      aggregation_strategy="simple")
            logger.info("BERT NER pipeline loaded.")
        except Exception as e:
            logger.warning(f"BERT NER load failed (will use spaCy only): {e}")

        self._models_loaded = True

    # ==================================================================
    # PUBLIC ENTRY POINT
    # ==================================================================

    def extract(self, text: str) -> dict:
        """
        Main extraction method. Returns full structured dict with confidence scores.
        """
        self._ensure_models_loaded()
        logger.info(f"Starting NLP extraction on {len(text)} chars.")

        # Split text into sections for context-aware extraction
        sections = self._detect_sections(text)

        # Run spaCy & BERT NER on full text
        spacy_entities = self._run_spacy_ner(text)
        bert_entities = self._run_bert_ner(text)

        # --- Extract each field ---
        personal = self._extract_personal_info(text, spacy_entities, bert_entities)
        education = self._extract_education(sections.get("education", ""), text)
        experience = self._extract_experience(sections.get("experience", ""), text)
        skills = self._extract_skills(sections.get("skills", ""), text)
        certifications = self._extract_certifications(sections.get("certifications", ""), text)
        languages = self._extract_languages(sections.get("languages", ""), text)
        projects = self._extract_projects(sections.get("projects", ""), text)

        return {
            "personal_info": personal,
            "education": education,
            "experience": experience,
            "skills": skills,
            "certifications": certifications,
            "languages": languages,
            "projects": projects,
        }

    # ==================================================================
    # SECTION DETECTION
    # ==================================================================

    def _detect_sections(self, text: str) -> dict[str, str]:
        """
        Split resume text into logical sections using header patterns.
        Returns a dict of {section_name: section_text}.
        """
        lines = text.split("\n")
        sections = {}
        current_section = "header"
        current_lines = []

        for line in lines:
            # Detect section header (short line matching a section pattern)
            matched_section = None
            if len(line.strip()) < 60:  # Section headers are usually short
                for section_name, pattern in self.SECTION_PATTERNS.items():
                    if re.search(pattern, line):
                        matched_section = section_name
                        break

            if matched_section:
                # Save current section
                sections[current_section] = "\n".join(current_lines)
                current_section = matched_section
                current_lines = []
            else:
                current_lines.append(line)

        sections[current_section] = "\n".join(current_lines)
        return sections

    # ==================================================================
    # NER RUNNERS
    # ==================================================================

    def _run_spacy_ner(self, text: str) -> list[dict]:
        """Run spaCy NER and return entity list."""
        if not self._spacy_nlp:
            return []
        try:
            doc = self._spacy_nlp(text[:50000])  # Token limit safety
            return [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
        except Exception as e:
            logger.warning(f"spaCy NER error: {e}")
            return []

    def _run_bert_ner(self, text: str) -> list[dict]:
        """Run BERT NER pipeline and return entity list."""
        if not self._bert_ner:
            return []
        try:
            # BERT has token limits — process in chunks
            results = []
            chunk_size = 500
            words = text.split()
            for i in range(0, len(words), chunk_size):
                chunk = " ".join(words[i:i + chunk_size])
                entities = self._bert_ner(chunk)
                results.extend(entities)
            return results
        except Exception as e:
            logger.warning(f"BERT NER error: {e}")
            return []

    # ==================================================================
    # PERSONAL INFO
    # ==================================================================

    def _extract_personal_info(self, text: str, spacy_ents: list, bert_ents: list) -> dict:
        """Extract all personal fields with confidence scores."""
        name, name_conf = self._extract_name(text, spacy_ents, bert_ents)
        email, email_conf = self._extract_email(text)
        phone, phone_conf = self._extract_phone(text)
        address, addr_conf = self._extract_address(text, spacy_ents)
        dob, dob_conf = self._extract_dob(text)
        gender, gender_conf = self._extract_gender(text)
        linkedin, li_conf = self._extract_linkedin(text)
        github, gh_conf = self._extract_github(text)
        website, web_conf = self._extract_website(text)

        return {
            "full_name": {"value": name, "confidence": name_conf},
            "email": {"value": email, "confidence": email_conf},
            "phone": {"value": phone, "confidence": phone_conf},
            "address": {"value": address, "confidence": addr_conf},
            "date_of_birth": {"value": dob, "confidence": dob_conf},
            "gender": {"value": gender, "confidence": gender_conf},
            "linkedin": {"value": linkedin, "confidence": li_conf},
            "github": {"value": github, "confidence": gh_conf},
            "website": {"value": website, "confidence": web_conf},
            "nationality": {"value": "", "confidence": 0.0},
        }

    def _is_valid_name(self, name: str) -> bool:
        """Check if a string is likely a real person name and not a tech term."""
        if not name or len(name.strip()) < 3:
            return False
        words = name.strip().split()
        # Must have 2-5 words
        if not (2 <= len(words) <= 5):
            return False
        # Each word should be alphabetic (allow hyphens)
        for w in words:
            if not re.match(r"^[A-Za-z\-']+$", w):
                return False
        # Check blocklist — none of the words should be a known tech/tool term
        for w in words:
            if w.lower() in self.NAME_BLOCKLIST:
                return False
        # All words should start with uppercase
        if not all(w[0].isupper() for w in words):
            return False
        return True

    def _extract_name(self, text: str, spacy_ents: list, bert_ents: list) -> tuple[str, float]:
        """
        Extract candidate name using multiple strategies with validation.
        1. Labeled name line (Name: ...)
        2. BERT NER PERSON entities
        3. spaCy PERSON entities
        4. Heuristic: first valid-looking name line in top of resume
        """
        # Strategy 0: Explicit label
        m = re.search(r"(?:name|full\s*name)[:\s]+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})", text)
        if m:
            candidate = m.group(1).strip()
            if self._is_valid_name(candidate):
                return candidate, 0.95

        # Strategy 1: BERT PER entities
        for ent in bert_ents:
            if ent.get("entity_group") == "PER":
                candidate = ent["word"].strip()
                if self._is_valid_name(candidate):
                    return candidate, 0.92

        # Strategy 2: spaCy PERSON entities
        for ent in spacy_ents:
            if ent["label"] == "PERSON":
                candidate = ent["text"].strip()
                if self._is_valid_name(candidate):
                    return candidate, 0.85

        # Strategy 3: Heuristic — scan top 8 lines of resume
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        for line in lines[:8]:
            # Skip lines with emails, phones, URLs, digits, special chars
            if re.search(r"[@\d/\\:http|•\-_=]", line):
                continue
            # Skip long lines (likely sentences, not names)
            if len(line) > 50:
                continue
            if self._is_valid_name(line):
                return line, 0.72

        return "", 0.0

    def _extract_email(self, text: str) -> tuple[str, float]:
        matches = re.findall(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
        if matches:
            return matches[0].lower(), 0.99
        return "", 0.0

    def _extract_phone(self, text: str) -> tuple[str, float]:
        """Extract phone using multiple patterns + phonenumbers library."""
        patterns = [
            r"\+?[\d\s\-().]{10,18}(?=\s|$)",
            r"(?:phone|mobile|cell|tel)[:\s]*([+\d\s\-().]{9,18})",
        ]
        for pattern in patterns:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                raw = m.group(1) if m.lastindex else m.group()
                cleaned = re.sub(r"[^\d+]", "", raw)
                if len(cleaned) >= 10:
                    return cleaned, 0.95
        return "", 0.0

    def _extract_address(self, text: str, spacy_ents: list) -> tuple[str, float]:
        """Extract address — looks for explicit address labels first, then GPE entities."""
        # Strategy 1: Explicit labeled address line
        patterns = [
            r"(?:address|location|residing\s+at|resident\s+of|current\s+address)[:\s]+([^\n]{10,150})",
            r"(?:city|town)[:\s]+([A-Za-z\s,]+)",
            # Indian pin code pattern
            r"([A-Za-z\s,]+(?:,\s*[A-Za-z\s]+)?\s*[-–]?\s*\d{6})",
            # City, State pattern
            r"([A-Z][a-z]+(?:,\s*[A-Z][a-z]+){1,3}(?:,\s*\d{6})?)",
        ]
        for pattern in patterns:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                candidate = m.group(1).strip()
                # Make sure it doesn't look like a skills list
                tech_words = ["python", "java", "node", "react", "aws", "api", "sql", "ai", "ml"]
                if not any(tw in candidate.lower() for tw in tech_words):
                    if len(candidate) > 5:
                        return candidate, 0.82

        # Strategy 2: spaCy GPE/LOC entities (filter out tech terms)
        gpe_ents = [
            e["text"] for e in spacy_ents
            if e["label"] in ("GPE", "LOC")
            and e["text"].lower() not in self.NAME_BLOCKLIST
            and len(e["text"]) > 3
        ]
        if gpe_ents:
            return ", ".join(gpe_ents[:3]), 0.60

        return "", 0.0

    def _extract_dob(self, text: str) -> tuple[str, float]:
        """Extract date of birth using labeled patterns."""
        patterns = [
            r"(?:d\.?o\.?b|date of birth|born)[:\s]*(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})",
            r"(?:d\.?o\.?b|date of birth|born)[:\s]*(\d{1,2}\s+\w+\s+\d{4})",
        ]
        for p in patterns:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                try:
                    dt = date_parser.parse(m.group(1), dayfirst=True)
                    return dt.strftime("%Y-%m-%d"), 0.90
                except Exception:
                    return m.group(1), 0.75
        return "", 0.0

    def _extract_gender(self, text: str) -> tuple[str, float]:
        m = re.search(
            r"(?:gender|sex)[:\s]*(male|female|other|prefer not|non-binary|m\b|f\b)",
            text, re.IGNORECASE
        )
        if m:
            gender_map = {"m": "Male", "f": "Female"}
            val = m.group(1).strip()
            val = gender_map.get(val.lower(), val.capitalize())
            return val, 0.92
        return "", 0.0

    def _extract_linkedin(self, text: str) -> tuple[str, float]:
        m = re.search(r"linkedin\.com/in/[\w\-]+", text, re.IGNORECASE)
        return (m.group(), 0.99) if m else ("", 0.0)

    def _extract_github(self, text: str) -> tuple[str, float]:
        m = re.search(r"github\.com/[\w\-]+", text, re.IGNORECASE)
        return (m.group(), 0.99) if m else ("", 0.0)

    def _extract_website(self, text: str) -> tuple[str, float]:
        m = re.search(r"https?://(?!linkedin|github)[\w./\-]+", text, re.IGNORECASE)
        return (m.group(), 0.85) if m else ("", 0.0)

    # ==================================================================
    # EDUCATION
    # ==================================================================

    def _extract_education(self, section_text: str, full_text: str) -> list[dict]:
        """Parse education entries — uses full degree patterns and deduplicates."""
        text = section_text if len(section_text) > 100 else full_text
        entries = []
        seen_institutions = set()

        # Use full degree patterns for better quality matching
        for pattern in self.DEGREE_FULL_PATTERNS:
            for m in re.finditer(pattern, text, re.IGNORECASE):
                degree_raw = m.group().strip()

                # Get surrounding context (200 chars after match)
                start = m.start()
                context = text[max(0, start-50):start+300]

                institution = self._extract_institution(context, text)
                year_end = self._extract_year(context)
                grade = self._extract_grade(context)
                field = self._extract_field_of_study(context)

                # Deduplicate by institution name
                inst_key = institution.lower()[:40] if institution else degree_raw.lower()[:20]
                if inst_key in seen_institutions:
                    continue
                seen_institutions.add(inst_key)

                # Clean degree name
                degree_clean = self._normalize_degree(degree_raw)

                entry = {
                    "degree": degree_clean,
                    "field_of_study": field,
                    "institution": institution,
                    "year_start": None,
                    "year_end": year_end,
                    "grade": grade,
                    "confidence": 0.82,
                }
                entries.append(entry)

        return entries[:4]  # Max 4 education entries

    def _normalize_degree(self, raw: str) -> str:
        """Convert raw degree text to clean standard form."""
        raw_lower = raw.lower().strip()
        degree_map = {
            "b.tech": "B.Tech", "btech": "B.Tech", "b tech": "B.Tech",
            "b.e": "B.E", "bachelor of engineering": "B.E",
            "bachelor of technology": "B.Tech",
            "b.sc": "B.Sc", "bsc": "B.Sc", "bachelor of science": "B.Sc",
            "b.com": "B.Com", "bachelor of commerce": "B.Com",
            "bachelor of arts": "B.A",
            "m.tech": "M.Tech", "master of technology": "M.Tech",
            "m.sc": "M.Sc", "master of science": "M.Sc",
            "mba": "MBA", "master of business": "MBA",
            "master of arts": "M.A",
            "phd": "Ph.D", "ph.d": "Ph.D", "doctorate": "Ph.D",
            "diploma": "Diploma",
            "intermediate": "Intermediate (12th)",
            "higher secondary": "HSC (12th)",
            "secondary school": "SSC (10th)",
            "10th": "SSC (10th)", "12th": "HSC (12th)",
            "sslc": "SSLC (10th)", "hsc": "HSC (12th)", "ssc": "SSC (10th)",
        }
        for key, val in degree_map.items():
            if key in raw_lower:
                return val
        # Return title-cased version of raw
        return raw.title()[:50]

    def _extract_field_of_study(self, text: str) -> str:
        common_fields = [
            "computer science", "information technology", "software engineering",
            "electronics", "electrical", "mechanical", "civil", "data science",
            "business administration", "commerce", "arts", "science", "mathematics"
        ]
        text_lower = text.lower()
        for field in common_fields:
            if field in text_lower:
                return field.title()
        return ""

    def _extract_institution(self, block: str, full_text: str) -> str:
        """Find institution name — strips dates and cleans the result."""
        patterns = [
            r"([A-Z][a-zA-Z\s&,'.()\-]{5,60}(?:university|college|institute|school|iit|nit|bits|iiit|academy|polytechnic)[a-zA-Z\s,.()\-]{0,40})",
            r"((?:university|college|institute|school)\s+of\s+[A-Za-z\s,&.]{3,50})",
        ]
        for p in patterns:
            m = re.search(p, block, re.IGNORECASE)
            if m:
                name = m.group(1).strip()
                # Remove any trailing date patterns like "Sep 2023 May 2027"
                name = re.sub(r"\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}.*", "", name, flags=re.IGNORECASE)
                name = re.sub(r"\s+\d{4}\s*[-–]\s*\d{4}", "", name)
                name = re.sub(r"\s+\d{4}$", "", name)
                return name.strip()
        return ""

    def _extract_year(self, text: str) -> str:
        m = re.search(r"(19|20)\d{2}", text)
        return m.group() if m else ""

    def _extract_grade(self, text: str) -> str:
        patterns = [
            r"(\d+\.?\d*\s*(?:cgpa|gpa|%|percent|grade))",
            r"(?:cgpa|gpa)[:\s]*(\d+\.?\d*)",
            r"(\d{2,3}\.?\d*\s*%)"
        ]
        for p in patterns:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                return m.group().strip()
        return ""

    # ==================================================================
    # EXPERIENCE
    # ==================================================================

    def _extract_experience(self, section_text: str, full_text: str) -> list[dict]:
        """Parse work experience entries."""
        text = section_text if len(section_text) > 100 else full_text
        entries = []

        # Date range pattern to identify job blocks
        date_range_pattern = re.compile(
            r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[\s,]*"
            r"(19|20)\d{2}\s*(?:–|-|to)\s*"
            r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)?[a-z]*[\s,]*"
            r"(19|20)?\d{0,4}|present|current",
            re.IGNORECASE
        )

        # Split text on date ranges to find job blocks
        splits = list(date_range_pattern.finditer(text))
        for i, match in enumerate(splits):
            end_pos = splits[i + 1].start() if i + 1 < len(splits) else len(text)
            block = text[match.start():end_pos]

            date_str = match.group()
            start_date, end_date = self._parse_date_range(date_str)

            entry = {
                "company": self._extract_company_name(block),
                "role": self._extract_job_title(block),
                "start_date": start_date,
                "end_date": end_date,
                "duration_months": self._calculate_duration(start_date, end_date),
                "location": "",
                "description": self._clean_field(block[:300]),
                "confidence": 0.78,
            }
            if entry["company"] or entry["role"]:
                entries.append(entry)

        return entries[:10]

    def _parse_date_range(self, date_str: str) -> tuple[str, str]:
        """Parse 'Jun 2020 - Dec 2022' into two date strings."""
        parts = re.split(r"\s*(?:–|-|to)\s*", date_str, maxsplit=1)
        start = parts[0].strip() if parts else ""
        end = parts[1].strip() if len(parts) > 1 else "Present"
        return start, end

    def _calculate_duration(self, start: str, end: str) -> Optional[int]:
        """Calculate duration in months between two date strings."""
        try:
            start_dt = date_parser.parse(start, default=datetime(2000, 1, 1))
            if end.lower() in ("present", "current", "now", ""):
                end_dt = datetime.now()
            else:
                end_dt = date_parser.parse(end, default=datetime(2000, 1, 1))
            delta = relativedelta(end_dt, start_dt)
            return max(0, delta.years * 12 + delta.months)
        except Exception:
            return None

    def _extract_company_name(self, block: str) -> str:
        """Extract company name using spaCy ORG or common patterns."""
        if self._spacy_nlp:
            doc = self._spacy_nlp(block[:300])
            orgs = [e.text for e in doc.ents if e.label_ == "ORG"]
            if orgs:
                return orgs[0]
        # Fallback: first capitalized phrase
        m = re.search(r"([A-Z][a-zA-Z&.,\s]{2,40}(?:Ltd|Inc|Corp|Pvt|Technologies|Solutions|Services)?)", block)
        return m.group(1).strip() if m else ""

    def _extract_job_title(self, block: str) -> str:
        titles = [
            "software engineer", "developer", "analyst", "manager", "consultant",
            "architect", "lead", "senior", "junior", "intern", "associate",
            "director", "head", "officer", "specialist", "coordinator",
            "data scientist", "devops", "cloud engineer", "full stack"
        ]
        block_lower = block.lower()
        for title in titles:
            if title in block_lower:
                idx = block_lower.index(title)
                return block[max(0, idx-10):idx+len(title)+20].strip()
        return ""

    # ==================================================================
    # SKILLS
    # ==================================================================

    def _extract_skills(self, section_text: str, full_text: str) -> list[dict]:
        """Extract and categorize skills using keyword matching + ML taxonomy."""
        text = (section_text + "\n" + full_text).lower()
        found_skills = []
        seen = set()

        # Technical skills
        for category, skill_list in self.TECHNICAL_SKILLS.items():
            for skill in skill_list:
                if skill in text and skill not in seen:
                    seen.add(skill)
                    found_skills.append({
                        "name": skill.title() if len(skill) > 3 else skill.upper(),
                        "category": "technical",
                        "sub_category": category,
                        "confidence": 0.90,
                    })

        # Soft skills
        for skill in self.SOFT_SKILLS:
            if skill in text and skill not in seen:
                seen.add(skill)
                found_skills.append({
                    "name": skill.title(),
                    "category": "soft",
                    "sub_category": "interpersonal",
                    "confidence": 0.85,
                })

        return found_skills

    # ==================================================================
    # CERTIFICATIONS
    # ==================================================================

    def _extract_certifications(self, section_text: str, full_text: str) -> list[dict]:
        text = section_text if len(section_text) > 50 else full_text
        cert_patterns = [
            r"(AWS Certified[\w\s\-]+)",
            r"(Google (?:Cloud|Professional)[\w\s\-]+)",
            r"(Microsoft (?:Certified|Azure)[\w\s\-]+Certification[\w\s\-]*)",
            r"(Certified[\w\s\-]{5,50}(?:Professional|Engineer|Developer|Administrator)?)",
            r"([\w\s]+(?:certification|certificate|certified)[\w\s\-]*)",
            r"(PMP|CISSP|CCNA|CCNP|CEH|CISA|CPA|CFA|Six Sigma[\w\s]*)",
        ]
        certs = []
        seen = set()
        for pattern in cert_patterns:
            for m in re.finditer(pattern, text, re.IGNORECASE):
                name = m.group(1).strip()
                if name.lower() not in seen and len(name) > 5:
                    seen.add(name.lower())
                    certs.append({
                        "name": name,
                        "issuer": "",
                        "year": self._extract_year(m.group()),
                        "confidence": 0.82,
                    })
        return certs[:10]

    # ==================================================================
    # LANGUAGES
    # ==================================================================

    def _extract_languages(self, section_text: str, full_text: str) -> list[str]:
        text = section_text if len(section_text) > 20 else full_text
        known_languages = [
            "english", "hindi", "tamil", "telugu", "kannada", "malayalam",
            "bengali", "marathi", "gujarati", "punjabi", "urdu", "odia",
            "french", "german", "spanish", "mandarin", "arabic", "japanese",
            "korean", "portuguese", "italian", "russian",
        ]
        found = []
        text_lower = text.lower()
        for lang in known_languages:
            if lang in text_lower:
                found.append(lang.capitalize())
        return found

    # ==================================================================
    # PROJECTS
    # ==================================================================

    def _extract_projects(self, section_text: str, full_text: str) -> list[dict]:
        text = section_text if len(section_text) > 100 else ""
        if not text:
            return []

        projects = []
        lines = text.split("\n")
        current_project = None

        for line in lines:
            line = line.strip()
            if not line:
                continue
            # New project usually starts with capitalized title or number
            if re.match(r"^(\d+[\.\)]\s*)?[A-Z]", line) and len(line) < 80:
                if current_project:
                    projects.append(current_project)
                current_project = {
                    "title": line,
                    "description": "",
                    "technologies": [],
                    "confidence": 0.75,
                }
            elif current_project:
                current_project["description"] += " " + line
                # Extract technologies mentioned
                for tech_list in self.TECHNICAL_SKILLS.values():
                    for tech in tech_list:
                        if tech in line.lower():
                            current_project["technologies"].append(tech.title())

        if current_project:
            projects.append(current_project)

        return projects[:8]

    # ==================================================================
    # UTILITIES
    # ==================================================================

    def _clean_field(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()
