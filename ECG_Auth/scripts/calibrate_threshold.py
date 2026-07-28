from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from services.inference_service import (  # noqa: E402
    extract_embeddings_from_waveform,
    robust_multibeat_similarity,
)


CONFIG_PATH = BASE_DIR / "models" / "plain_cnn1d_config.json"
DEFAULT_WAVEFORM_DIR = BASE_DIR / "data" / "extracted" / "raw"
DEFAULT_OUTPUT_PATH = BASE_DIR / "outputs" / "threshold_calibration.json"


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"JSON root must be an object: {path}")

    return data


def resolve_subject_id(data: dict, path: Path) -> str:
    for key in ("subject_id", "user_id", "patient_id"):
        value = str(data.get(key) or "").strip().upper()
        if re.fullmatch(r"S\d{3}", value):
            return value

    match = re.search(r"(S\d{3})", path.name, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()

    return ""


def load_waveform_record(path: Path) -> dict | None:
    try:
        data = load_json(path)
        subject_id = resolve_subject_id(data, path)
        amplitude = data.get("amplitude")

        if not subject_id or not isinstance(amplitude, list) or len(amplitude) == 0:
            return None

        sampling_rate = int(float(data.get("sampling_rate") or 500))
        embeddings, segmentation = extract_embeddings_from_waveform(
            waveform_values=amplitude,
            sampling_rate=sampling_rate,
        )

        return {
            "path": str(path),
            "subject_id": subject_id,
            "sampling_rate": sampling_rate,
            "embedding_count": int(embeddings.shape[0]),
            "embeddings": embeddings,
            "segmentation": segmentation,
        }
    except Exception as error:
        return {
            "path": str(path),
            "subject_id": "",
            "error": str(error),
        }


def collect_records(waveform_dir: Path) -> tuple[list[dict], list[dict]]:
    records = []
    skipped = []

    for path in sorted(waveform_dir.glob("*_model_waveform.json")):
        record = load_waveform_record(path)

        if not record:
            skipped.append({"path": str(path), "error": "missing_subject_or_signal"})
            continue

        if record.get("error"):
            skipped.append(record)
            continue

        records.append(record)

    return records, skipped


def score_pairs(records: list[dict]) -> tuple[list[dict], list[dict]]:
    genuine = []
    impostor = []

    for left, right in combinations(records, 2):
        similarity, detail = robust_multibeat_similarity(
            left["embeddings"],
            right["embeddings"],
        )

        row = {
            "left": left["path"],
            "right": right["path"],
            "left_subject": left["subject_id"],
            "right_subject": right["subject_id"],
            "similarity": round(float(similarity), 6),
            "detail": detail,
        }

        if left["subject_id"] == right["subject_id"]:
            genuine.append(row)
        else:
            impostor.append(row)

    return genuine, impostor


def summarize_scores(scores: list[float]) -> dict:
    if not scores:
        return {"count": 0}

    values = np.asarray(scores, dtype=np.float64)
    return {
        "count": int(values.size),
        "min": round(float(np.min(values)), 6),
        "p05": round(float(np.percentile(values, 5)), 6),
        "median": round(float(np.median(values)), 6),
        "p95": round(float(np.percentile(values, 95)), 6),
        "max": round(float(np.max(values)), 6),
        "mean": round(float(np.mean(values)), 6),
    }


def recommend_threshold(genuine_scores: list[float], impostor_scores: list[float]) -> dict:
    if not genuine_scores or not impostor_scores:
        return {
            "threshold": None,
            "reason": "Need both genuine and impostor pairs.",
        }

    candidates = sorted(set(genuine_scores + impostor_scores))
    best = None

    for threshold in candidates:
        far = float(np.mean([score >= threshold for score in impostor_scores]))
        frr = float(np.mean([score < threshold for score in genuine_scores]))
        objective = (abs(far - frr), far + frr)

        if best is None or objective < best["objective"]:
            best = {
                "threshold": float(threshold),
                "far": far,
                "frr": frr,
                "objective": objective,
            }

    max_impostor = max(impostor_scores)
    min_genuine = min(genuine_scores)
    separated = max_impostor < min_genuine
    margin_threshold = (max_impostor + min_genuine) / 2.0 if separated else None

    recommended = margin_threshold if margin_threshold is not None else best["threshold"]

    return {
        "threshold": round(float(recommended), 6),
        "eer_like_threshold": round(float(best["threshold"]), 6),
        "far_at_eer_like": round(float(best["far"]), 6),
        "frr_at_eer_like": round(float(best["frr"]), 6),
        "separated": bool(separated),
        "margin_threshold": (
            round(float(margin_threshold), 6) if margin_threshold is not None else None
        ),
        "max_impostor": round(float(max_impostor), 6),
        "min_genuine": round(float(min_genuine), 6),
    }


def write_config_threshold(threshold: float, report_path: Path) -> None:
    config = load_json(CONFIG_PATH)
    config["threshold"] = round(float(threshold), 6)
    config["threshold_source"] = (
        f"calibrated from local waveform distributions: {report_path.name}"
    )

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--waveform-dir", type=Path, default=DEFAULT_WAVEFORM_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--write-config", action="store_true")
    args = parser.parse_args()

    records, skipped = collect_records(args.waveform_dir)
    genuine, impostor = score_pairs(records)
    genuine_scores = [row["similarity"] for row in genuine]
    impostor_scores = [row["similarity"] for row in impostor]
    recommendation = recommend_threshold(genuine_scores, impostor_scores)

    subjects = sorted({record["subject_id"] for record in records})
    report = {
        "record_count": len(records),
        "subject_count": len(subjects),
        "subjects": subjects,
        "skipped_count": len(skipped),
        "skipped": skipped[:50],
        "genuine_summary": summarize_scores(genuine_scores),
        "impostor_summary": summarize_scores(impostor_scores),
        "recommendation": recommendation,
        "genuine_pairs": genuine,
        "impostor_pairs": impostor,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    threshold = recommendation.get("threshold")
    if args.write_config and threshold is not None:
        write_config_threshold(float(threshold), args.output)

    print(json.dumps({
        "records": len(records),
        "subjects": len(subjects),
        "genuine_pairs": len(genuine),
        "impostor_pairs": len(impostor),
        "recommended_threshold": threshold,
        "output": str(args.output),
        "config_updated": bool(args.write_config and threshold is not None),
    }, ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
