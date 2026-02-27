# ============================================================
# backend/core/evaluator.py
# Accuracy evaluation: Precision, Recall, F1, Field-level accuracy
# ============================================================

import json
import re
from typing import Any
from loguru import logger


class ResumeEvaluator:
    """
    Evaluates NLP extraction quality by comparing outputs against ground truth.

    Metrics computed:
    - Per-field exact match accuracy
    - Token-level Precision / Recall / F1 for text fields
    - List field set-based precision/recall (skills, education, etc.)
    - Overall weighted F1
    """

    TEXT_FIELDS = ["full_name", "email", "phone", "address", "date_of_birth", "gender"]
    LIST_FIELDS = ["education", "experience", "skills", "certifications", "languages"]

    def evaluate(self, extracted: dict, ground_truth: dict) -> dict:
        """
        Run full evaluation between extracted and ground truth data.
        Returns evaluation report dict.
        """
        field_results = []

        # Flatten extracted personal info
        extracted_flat = self._flatten_personal(extracted)
        truth_flat = self._flatten_personal(ground_truth)

        # Text field evaluation
        for field in self.TEXT_FIELDS:
            pred = str(extracted_flat.get(field, "")).strip().lower()
            truth = str(truth_flat.get(field, "")).strip().lower()
            metrics = self._evaluate_text_field(pred, truth)
            field_results.append({"field": field, **metrics})

        # List field evaluation
        for field in self.LIST_FIELDS:
            pred_items = self._extract_list_values(extracted.get(field, []), field)
            truth_items = self._extract_list_values(ground_truth.get(field, []), field)
            metrics = self._evaluate_list_field(pred_items, truth_items)
            field_results.append({"field": field, **metrics})

        # Overall metrics
        overall = self._compute_overall(field_results)

        return {
            "overall_precision": overall["precision"],
            "overall_recall": overall["recall"],
            "overall_f1": overall["f1"],
            "overall_accuracy": overall["accuracy"],
            "field_results": field_results,
        }

    # ------------------------------------------------------------------
    # Text Field Evaluation (token overlap)
    # ------------------------------------------------------------------

    def _evaluate_text_field(self, predicted: str, truth: str) -> dict:
        """Token-level P/R/F1 for a single text field."""
        if not predicted and not truth:
            return {"precision": 1.0, "recall": 1.0, "f1_score": 1.0, "accuracy": 1.0, "sample_count": 1}
        if not predicted or not truth:
            return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "accuracy": 0.0, "sample_count": 1}

        pred_tokens = set(self._tokenize(predicted))
        truth_tokens = set(self._tokenize(truth))

        tp = len(pred_tokens & truth_tokens)
        fp = len(pred_tokens - truth_tokens)
        fn = len(truth_tokens - pred_tokens)

        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0
        accuracy = 1.0 if predicted == truth else (tp / max(len(truth_tokens), 1))

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "sample_count": 1,
        }

    # ------------------------------------------------------------------
    # List Field Evaluation (set overlap)
    # ------------------------------------------------------------------

    def _evaluate_list_field(self, predicted: list[str], truth: list[str]) -> dict:
        """Set-based P/R/F1 for list fields like skills, education."""
        pred_set = {self._normalize(x) for x in predicted}
        truth_set = {self._normalize(x) for x in truth}

        if not pred_set and not truth_set:
            return {"precision": 1.0, "recall": 1.0, "f1_score": 1.0, "accuracy": 1.0, "sample_count": 0}

        tp = len(pred_set & truth_set)
        fp = len(pred_set - truth_set)
        fn = len(truth_set - pred_set)

        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0
        accuracy = tp / max(len(truth_set), 1)

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "sample_count": len(truth_set),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def _normalize(self, text: str) -> str:
        return re.sub(r"\s+", " ", text.lower().strip())

    def _flatten_personal(self, data: dict) -> dict:
        """Extract personal_info values (handles nested {value, confidence} dicts)."""
        personal = data.get("personal_info", {})
        flat = {}
        for key, val in personal.items():
            if isinstance(val, dict):
                flat[key] = val.get("value", "")
            else:
                flat[key] = str(val) if val else ""
        return flat

    def _extract_list_values(self, items: list, field: str) -> list[str]:
        """Convert list of dicts to list of strings for comparison."""
        result = []
        for item in items:
            if isinstance(item, str):
                result.append(item)
            elif isinstance(item, dict):
                if field == "skills":
                    result.append(item.get("name", ""))
                elif field == "education":
                    result.append(f"{item.get('degree', '')} {item.get('institution', '')}".strip())
                elif field == "experience":
                    result.append(f"{item.get('role', '')} {item.get('company', '')}".strip())
                elif field == "certifications":
                    result.append(item.get("name", ""))
                elif field == "languages":
                    result.append(item.get("name", str(item)))
        return [r for r in result if r]

    def _compute_overall(self, field_results: list) -> dict:
        """Macro-average across all fields."""
        if not field_results:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}

        p = sum(f["precision"] for f in field_results) / len(field_results)
        r = sum(f["recall"] for f in field_results) / len(field_results)
        f1 = sum(f["f1_score"] for f in field_results) / len(field_results)
        acc = sum(f["accuracy"] for f in field_results) / len(field_results)

        return {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "accuracy": round(acc, 4),
        }


# ============================================================
# Standalone evaluation script (used from CLI)
# ============================================================

def run_evaluation_from_files(extracted_json_path: str, ground_truth_json_path: str) -> dict:
    """
    CLI-friendly evaluation function.
    Load two JSON files and compute metrics.
    """
    with open(extracted_json_path) as f:
        extracted = json.load(f)
    with open(ground_truth_json_path) as f:
        ground_truth = json.load(f)

    evaluator = ResumeEvaluator()
    report = evaluator.evaluate(extracted, ground_truth)

    print("\n" + "="*60)
    print("EVALUATION REPORT")
    print("="*60)
    print(f"Overall Precision : {report['overall_precision']:.4f}")
    print(f"Overall Recall    : {report['overall_recall']:.4f}")
    print(f"Overall F1 Score  : {report['overall_f1']:.4f}")
    print(f"Overall Accuracy  : {report['overall_accuracy']:.4f}")
    print("\nField-level Results:")
    print("-"*60)
    for result in report["field_results"]:
        print(f"  {result['field']:20s} | P={result['precision']:.3f} R={result['recall']:.3f} F1={result['f1_score']:.3f}")
    print("="*60)

    return report


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python evaluator.py <extracted.json> <ground_truth.json>")
    else:
        run_evaluation_from_files(sys.argv[1], sys.argv[2])
