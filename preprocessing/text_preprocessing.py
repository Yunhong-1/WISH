"""Extract treatment details and English descriptions from clinical records.

Input contract: all records must already have been de-identified and reviewed
before this script reads them. This is an extraction tool, not a de-identifier.
Use study codes in paths; remove identifiers from text, visible scan labels
and image metadata. Send only to a service approved for these data.
Have a physician verify the extracted treatment details before use.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests


MAX_RETRIES = 3
RATE_LIMIT_SEC = 2
REGIMEN_ALONE = "TACE alone"
REGIMEN_COMBINATION = (
    "TACE combined with immune checkpoint inhibitors and antiangiogenic agents"
)
NOT_SPECIFIED = "not_specified"
OUTPUT_FIELDS = (
    "interventional_approach",
    "principal_procedures",
    "chemotherapy_agents",
    "embolic_materials",
    "regimen_class",
    "english_treatment_description",
)
IMAGE_MIME_TYPES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"
}

EXTRACTION_PROMPT = f"""
Review the supplied progress notes and records of pretreatment discussions for
one patient. Extract the documented treatment details and prepare an English
treatment description.

Work through the following steps before returning the final result:
1. Read all supplied records together. Identify the treatment episode being
   described and distinguish planned treatment from treatment documented as
   received. Use only information supported by these records.
2. Identify the interventional approach, principal procedures, chemotherapy
   agents, and embolic materials. Retain documented names and procedural details;
   do not invent drugs, materials, doses, or procedures.
3. Classify the documented regimen as exactly one of:
   - {REGIMEN_ALONE}
   - {REGIMEN_COMBINATION}
   The combination class requires evidence of TACE, immune checkpoint inhibitors,
   and antiangiogenic agents. Absence of a mention of combination therapy is not
   sufficient evidence for TACE alone. If the records are incomplete, conflicting,
   or do not support either class, set regimen_class to {NOT_SPECIFIED}.
4. Write one concise English paragraph describing the documented treatment,
   including the supported regimen classification and extracted procedural,
   chemotherapy, and embolic-material details. Preserve whether treatment was
   planned or received. Do not add clinical outcomes or unsupported information.
5. Check that each extracted field and the English description agree with the
   source records and with one another.

Use {NOT_SPECIFIED} for information that cannot be established from the records.
If the records explicitly state that an agent or material was not used, report
that absence rather than treating it as missing information.

Return only a JSON object with these six string fields:
interventional_approach, principal_procedures, chemotherapy_agents,
embolic_materials, regimen_class, english_treatment_description.
""".strip()


def build_record_parts(paths: list[Path]) -> list[dict]:
    """Combine one patient's already de-identified records into one request."""
    parts = [{"text": EXTRACTION_PROMPT}]
    for index, path in enumerate(paths, start=1):
        parts.append({"text": f"Record {index}:"})
        suffix = path.suffix.lower()
        if suffix == ".txt":
            text = path.read_text(encoding="utf-8-sig").strip()
            if not text:
                raise ValueError(f"Record text is empty: {path.name}")
            parts.append({"text": text})
        elif suffix in IMAGE_MIME_TYPES:
            # Base64 transports the original bytes, including any embedded metadata; it does not redact them.
            parts.append({"inlineData": {
                "mimeType": IMAGE_MIME_TYPES[suffix],
                "data": base64.b64encode(path.read_bytes()).decode("utf-8"),
            }})
        else:
            raise ValueError(f"Unsupported record format: {suffix}")
    return parts


def validate_extraction(record: dict) -> None:
    """Validate output field types and treatment regimen labels."""
    if not isinstance(record, dict) or any(
        not isinstance(record.get(field), str) or not record[field].strip()
        for field in OUTPUT_FIELDS
    ):
        raise ValueError("The extraction result must contain six non-empty string fields.")
    if record["regimen_class"] not in (REGIMEN_ALONE, REGIMEN_COMBINATION, NOT_SPECIFIED):
        raise ValueError("Invalid treatment regimen label.")


def call_api(record_paths: list[Path], endpoint: str, api_key: str) -> dict:
    """Extract one patient's treatment details using Gemini generateContent."""
    address = urlsplit(endpoint)
    if address.scheme != "https" or not address.hostname or address.username or address.password:
        raise ValueError("Configure a direct, approved HTTPS endpoint")
    properties = {field: {"type": "STRING"} for field in OUTPUT_FIELDS}
    properties["regimen_class"]["enum"] = [REGIMEN_ALONE, REGIMEN_COMBINATION, NOT_SPECIFIED]
    payload = {
        "contents": [{"parts": build_record_parts(record_paths)}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT", "properties": properties,
                "required": list(OUTPUT_FIELDS), "propertyOrdering": list(OUTPUT_FIELDS),
            },
        },
    }
    # External transfer: record numbers replace filenames in the request, but the record contents are not redacted.
    response = requests.post(
        endpoint,
        headers={"Content-Type": "application/json", "X-goog-api-key": api_key},
        json=payload,
        timeout=120,
        allow_redirects=False,
    )
    if 300 <= response.status_code < 400:
        raise RuntimeError("Endpoint redirected; configure the approved endpoint directly")
    response.raise_for_status()
    result = response.json()
    if not result.get("candidates"):
        raise RuntimeError("The API response does not contain candidates.")
    parts = result["candidates"][0]["content"]["parts"]
    text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    data = json.loads(text)
    validate_extraction(data)
    return {field: data[field] for field in OUTPUT_FIELDS}


def collect_records(root: Path) -> list[tuple[str, str, str, list[Path]]]:
    """Collect each patient's records from center/patient_id/record_file paths."""
    tasks = []
    for center in sorted(path for path in root.iterdir() if path.is_dir()):
        for patient in sorted(path for path in center.iterdir() if path.is_dir()):
            paths = sorted(path for path in patient.rglob("*") if path.is_file()
                           and path.suffix.lower() in {".txt", *IMAGE_MIME_TYPES})
            if paths:
                tasks.append((f"{center.name}_{patient.name}", center.name, patient.name, paths))
    return tasks


def load_completed_uids(path: Path) -> set[str]:
    """Load completed record IDs whose results match the current output schema."""
    completed = set()
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                try:
                    validate_extraction(record)
                except ValueError:
                    continue
                if "uid" in record:
                    completed.add(record["uid"])
    return completed


def extract_records(root: Path, output: Path, failure_log: Path,
                    endpoint: str, api_key: str) -> None:
    """Append per-patient JSONL results and log failures after retries."""
    if not endpoint or not api_key:
        raise ValueError("Configure GEMINI_API_ENDPOINT and GEMINI_API_KEY.")
    if not root.is_dir():
        raise NotADirectoryError(root)
    tasks = collect_records(root)
    if not tasks:
        raise ValueError("No records found. Organize inputs as center/patient_id/record_file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    failure_log.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_uids(output)
    failures = []
    # Keep the pseudonymous key for resumability, never persist source paths or raw exception text.
    for uid, center, patient_id, paths in tasks:
        if uid in completed:
            continue
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                data = call_api(paths, endpoint, api_key)
                break
            except Exception as error:
                if attempt < MAX_RETRIES:
                    time.sleep(attempt * 3)
                else:
                    failures.append({
                        "uid": uid, "error_type": type(error).__name__,
                        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    })
        else:
            continue
        record = {"uid": uid, "center": center, "patient_id": patient_id, **data}
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        completed.add(uid)
        print(f"Completed records: {len(completed)}")
        time.sleep(RATE_LIMIT_SEC)

    if failures:
        previous = json.loads(failure_log.read_text(encoding="utf-8")) if failure_log.exists() else []
        failure_log.write_text(
            json.dumps(previous + failures, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"Total completed records: {len(completed)}; failures in this run: {len(failures)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract treatment details from progress notes and pretreatment discussion records")
    parser.add_argument("root", type=Path, help="Input layout: center/patient_id/record_file")
    parser.add_argument("output", type=Path, help="Output JSONL file")
    parser.add_argument("--failure-log", type=Path, default=Path("extraction_failures.json"))
    parser.add_argument("--api-endpoint", default=os.getenv("GEMINI_API_ENDPOINT", ""),
                        help="Gemini 2.5 Pro generateContent endpoint URL")
    args = parser.parse_args()
    extract_records(args.root, args.output, args.failure_log,
                    args.api_endpoint, os.getenv("GEMINI_API_KEY", ""))


if __name__ == "__main__":
    main()
