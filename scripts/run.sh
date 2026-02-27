#!/bin/bash
# ============================================================
# scripts/run.sh — Start the Resume-to-DEET system
# ============================================================

set -e

echo "======================================================"
echo " Resume-to-DEET Registration System"
echo "======================================================"

# Check Python version
python_version=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "Python: $python_version"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
  source venv/bin/activate
  echo "Virtual env: activated"
fi

# Check spaCy model
python3 -c "import spacy; spacy.load('en_core_web_lg')" 2>/dev/null || {
  echo "Downloading spaCy model..."
  python3 -m spacy download en_core_web_lg
}

# Check Tesseract
tesseract --version >/dev/null 2>&1 || echo "⚠  Tesseract not found. Image OCR will be unavailable."

# Create required directories
mkdir -p data/uploads data/outputs logs

# Copy env if not exists
if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

# Start app
echo ""
echo "Starting server at http://localhost:8000"
echo "API Docs: http://localhost:8000/docs"
echo "======================================================"

cd backend/api
uvicorn main:app --host 0.0.0.0 --port 8000 --reload --log-level info
