#!/usr/bin/env python3
# ============================================================
# scripts/evaluate.py
# Standalone CLI evaluation script
# Usage: python evaluate.py [--resume path] [--truth path] [--all]
# ============================================================

import sys
import json
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from core.document_parser import DocumentParser
from core.nlp_extractor import NLPExtractor
from core.evaluator import ResumeEvaluator, run_evaluation_from_files


def run_full_pipeline_eval(resume_path: str, truth_path: str):
    """Parse resume, extract, then evaluate against ground truth."""
    print(f"\n{'='*65}")
    print(f"RESUME-TO-DEET EVALUATION SCRIPT")
    print(f"{'='*65}")
    print(f"Resume : {resume_path}")
    print(f"Truth  : {truth_path}")
    print(f"{'='*65}\n")

    # Step 1: Parse
    parser = DocumentParser()
    ext = Path(resume_path).suffix.lstrip(".")
    print("Step 1: Parsing resume...")
    text, ocr = parser.parse(resume_path, ext)
    print(f"  → {len(text)} chars extracted | OCR={ocr}")

    # Step 2: Extract
    extractor = NLPExtractor()
    print("\nStep 2: Running NLP extraction...")
    extracted = extractor.extract(text)
    print(f"  → Personal: {sum(1 for v in extracted['personal_info'].values() if isinstance(v, dict) and v.get('value'))} fields")
    print(f"  → Education entries: {len(extracted.get('education', []))}")
    print(f"  → Experience entries: {len(extracted.get('experience', []))}")
    print(f"  → Skills detected: {len(extracted.get('skills', []))}")

    # Step 3: Evaluate
    print("\nStep 3: Evaluating against ground truth...\n")
    with open(truth_path) as f:
        ground_truth = json.load(f)

    evaluator = ResumeEvaluator()
    report = evaluator.evaluate(extracted, ground_truth)

    # Print report
    print(f"{'='*65}")
    print(f"  OVERALL RESULTS")
    print(f"{'='*65}")
    print(f"  Precision : {report['overall_precision']:.4f}  ({report['overall_precision']*100:.1f}%)")
    print(f"  Recall    : {report['overall_recall']:.4f}  ({report['overall_recall']*100:.1f}%)")
    print(f"  F1 Score  : {report['overall_f1']:.4f}  ({report['overall_f1']*100:.1f}%)")
    print(f"  Accuracy  : {report['overall_accuracy']:.4f}  ({report['overall_accuracy']*100:.1f}%)")
    print(f"\n  FIELD-LEVEL BREAKDOWN")
    print(f"  {'Field':<20} {'P':>6} {'R':>6} {'F1':>6} {'Acc':>6}")
    print(f"  {'-'*50}")
    for r in report['field_results']:
        bar = '█' * int(r['f1_score'] * 15)
        print(f"  {r['field']:<20} {r['precision']:>6.3f} {r['recall']:>6.3f} {r['f1_score']:>6.3f} {r['accuracy']:>6.3f}  {bar}")
    print(f"{'='*65}\n")

    # Save report
    output_path = Path("data/outputs/evaluation_report.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved: {output_path}")


def evaluate_json_files(extracted_path: str, truth_path: str):
    """Evaluate two JSON files directly."""
    run_evaluation_from_files(extracted_path, truth_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resume-to-DEET Evaluation Script")
    parser.add_argument("--resume", help="Path to resume file (PDF/DOCX/TXT)")
    parser.add_argument("--truth", help="Path to ground truth JSON file")
    parser.add_argument("--extracted", help="Path to pre-extracted JSON (skip parsing)")
    parser.add_argument("--demo", action="store_true", help="Run demo with sample resume")

    args = parser.parse_args()

    if args.demo or (not args.resume and not args.extracted):
        # Demo mode
        sample_resume = "data/sample_resumes/priya_sharma_experienced.txt"
        sample_truth = "data/sample_resumes/priya_sharma_ground_truth.json"
        if Path(sample_resume).exists() and Path(sample_truth).exists():
            run_full_pipeline_eval(sample_resume, sample_truth)
        else:
            print("Sample files not found. Run from project root directory.")
    elif args.extracted:
        evaluate_json_files(args.extracted, args.truth)
    elif args.resume and args.truth:
        run_full_pipeline_eval(args.resume, args.truth)
    else:
        parser.print_help()
