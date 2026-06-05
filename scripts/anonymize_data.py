#!/usr/bin/env python3
"""
anonymize_data.py — Produce an anonymized version of the annotation export.

Replaces PII (annotator tokens, user_ids, names) with deterministic pseudonyms.
The output has the same on-disk shape as the admin export
(users.json + results/*.json), so scripts/analyze_annotations.py runs against
it unchanged.

Usage:
    python scripts/anonymize_data.py exported.zip -o anonymized.zip
    python scripts/anonymize_data.py data/ -o anon_data/
    python scripts/anonymize_data.py exported.zip -o anon.zip --mapping-out mapping.json

What is anonymized by default:
    token             "abc-xyz123"   -> "annotator-001"
    user_id           "alice_smith"  -> "user-001"   (test ids -> "test-001")
    name              "Alice Smith"  -> "Annotator 001"

What is preserved by default:
    pre_task_answers, feedback, queries, summaries, model metadata, paper_ids,
    choices (round1_ab, round1_cd, final), timing, timestamps, num_queries,
    pre_task_questions (the question definitions, not answers).

Test annotators (TEST_USER_IDS) are excluded unless --keep-test is passed.

Use --redact-free-text to redact pre_task_answers and feedback (free-text
fields that may leak identity if not reviewed). Use --redact-queries if the
queries themselves could be identifying. Use --truncate-timestamps to keep
only the date (drops time-of-day).
"""

import argparse
import io
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Optional


# Test user_ids — keep this in sync with analyze_annotations.py
TEST_USER_IDS = {
    "user_001",
    "user_002",
    "user_003",
    "user_004",
    "user_005",
    "user_006",
}

REDACTED = "[REDACTED]"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_export(path: str) -> tuple[dict, dict]:
    """Load users.json + result files from a ZIP or directory.

    Returns (users_dict, results_by_token). Each result keeps its raw JSON
    shape so we can round-trip it back out after rewriting.
    """
    if zipfile.is_zipfile(path):
        return _load_from_zip(path)
    if os.path.isdir(path):
        return _load_from_dir(path)
    sys.exit(f"Error: {path} is not a ZIP file or directory.")


def _load_from_zip(zip_path: str) -> tuple[dict, dict]:
    users = {}
    results = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        if "users.json" in zf.namelist():
            users = json.loads(zf.read("users.json"))
        for name in zf.namelist():
            if name.startswith("results/") and name.endswith(".json"):
                data = json.loads(zf.read(name))
                token = data.get("token") or Path(name).stem
                results[token] = data
    return users, results


def _load_from_dir(dir_path: str) -> tuple[dict, dict]:
    users = {}
    results = {}
    base = Path(dir_path)
    users_file = base / "users.json"
    if users_file.exists():
        users = json.loads(users_file.read_text())
    results_dir = base / "results"
    search_dir = results_dir if results_dir.is_dir() else base
    for f in sorted(search_dir.glob("*.json")):
        if f.name == "users.json":
            continue
        data = json.loads(f.read_text())
        token = data.get("token") or f.stem
        results[token] = data
    return users, results


# ---------------------------------------------------------------------------
# Pseudonym mapping
# ---------------------------------------------------------------------------


def build_pseudonym_map(
    users: dict,
    results: dict,
    keep_test: bool,
) -> dict:
    """Build a deterministic mapping from original identifiers to pseudonyms.

    Returns a dict with three sub-dicts: 'tokens', 'user_ids', 'names'.
    Tokens are sorted alphabetically so the pseudonym assignment is stable
    across runs against the same export.
    """
    all_tokens = sorted(set(users.keys()) | set(results.keys()))

    # Partition into test vs non-test based on user_id from users.json
    test_tokens = []
    real_tokens = []
    for t in all_tokens:
        uid = (users.get(t) or {}).get("user_id", "")
        if uid in TEST_USER_IDS:
            test_tokens.append(t)
        else:
            real_tokens.append(t)

    if not keep_test:
        all_tokens = real_tokens
        test_tokens = []

    token_map: dict[str, str] = {}
    user_id_map: dict[str, str] = {}
    name_map: dict[str, str] = {}

    # Assign real annotators first, then test (so real annotators get the low
    # numbers and the ordering is stable regardless of --keep-test).
    real_pseudonyms = _assign(
        real_tokens, users,
        token_prefix="annotator", user_prefix="user", name_prefix="Annotator",
    )
    test_pseudonyms = _assign(
        test_tokens, users,
        token_prefix="test-annotator", user_prefix="test", name_prefix="Test Annotator",
    )

    for orig, pseud in {**real_pseudonyms, **test_pseudonyms}.items():
        token_map[orig] = pseud["token"]
        orig_uid = (users.get(orig) or {}).get("user_id", "")
        if orig_uid:
            user_id_map[orig_uid] = pseud["user_id"]
        orig_name = (users.get(orig) or {}).get("name", "")
        if orig_name:
            name_map[orig_name] = pseud["name"]

    return {
        "tokens": token_map,
        "user_ids": user_id_map,
        "names": name_map,
    }


def _assign(
    tokens: list[str],
    users: dict,
    *,
    token_prefix: str,
    user_prefix: str,
    name_prefix: str,
) -> dict[str, dict]:
    """Assign sequential pseudonyms to a sorted list of original tokens."""
    out = {}
    for i, t in enumerate(tokens, start=1):
        n = f"{i:03d}"
        out[t] = {
            "token": f"{token_prefix}-{n}",
            "user_id": f"{user_prefix}-{n}",
            "name": f"{name_prefix} {n}",
        }
    return out


# ---------------------------------------------------------------------------
# Rewriting
# ---------------------------------------------------------------------------


def anonymize_users(
    users: dict,
    pmap: dict,
) -> dict:
    """Rewrite users.json with pseudonyms. Drops users not in the map."""
    out = {}
    for token, info in users.items():
        if token not in pmap["tokens"]:
            continue
        new_token = pmap["tokens"][token]
        new_user_id = pmap["user_ids"].get(info.get("user_id", ""), "")
        new_name = pmap["names"].get(info.get("name", ""), "")
        out[new_token] = {
            "user_id": new_user_id,
            "name": new_name,
            "num_queries": info.get("num_queries"),
            # pre_task_questions are question *definitions* (not answers), so
            # they don't contain annotator PII. Preserve verbatim.
            "pre_task_questions": info.get("pre_task_questions"),
        }
    return out


def anonymize_result(
    result: dict,
    pmap: dict,
    *,
    redact_free_text: bool,
    redact_queries: bool,
    truncate_timestamps: bool,
) -> Optional[dict]:
    """Rewrite a single result file. Returns None if the token isn't mapped."""
    orig_token = result.get("token", "")
    if orig_token not in pmap["tokens"]:
        return None

    new = dict(result)  # shallow copy
    new["token"] = pmap["tokens"][orig_token]
    new["user_id"] = pmap["user_ids"].get(result.get("user_id", ""), "")

    # pre_task_answers: free-text from annotator. Kept by default; redact
    # values (preserving keys) only on opt-in.
    answers = result.get("pre_task_answers") or {}
    if redact_free_text:
        new["pre_task_answers"] = {k: REDACTED for k in answers.keys()}
    else:
        new["pre_task_answers"] = answers

    # Annotations: copy and clean each
    new_annotations = []
    for ann in result.get("annotations", []):
        new_ann = dict(ann)
        if redact_queries:
            new_ann["query"] = REDACTED
        # feedback: free-text from annotator. Kept by default.
        if redact_free_text:
            fb = new_ann.get("feedback")
            if isinstance(fb, str) and fb.strip():
                new_ann["feedback"] = REDACTED
        if truncate_timestamps:
            ts = new_ann.get("timestamp", "")
            if isinstance(ts, str) and len(ts) >= 10:
                new_ann["timestamp"] = ts[:10]  # YYYY-MM-DD
        new_annotations.append(new_ann)
    new["annotations"] = new_annotations
    return new


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def write_output(
    users_out: dict,
    results_out: dict,
    out_path: str,
) -> None:
    """Write to a ZIP if the path ends in .zip, otherwise to a directory."""
    if out_path.endswith(".zip"):
        _write_zip(users_out, results_out, out_path)
    else:
        _write_dir(users_out, results_out, out_path)


def _write_zip(users: dict, results: dict, zip_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(zip_path)) or "."
    os.makedirs(parent, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("users.json", json.dumps(users, indent=2))
        for token, data in sorted(results.items()):
            zf.writestr(f"results/{token}.json", json.dumps(data, indent=2))


def _write_dir(users: dict, results: dict, dir_path: str) -> None:
    base = Path(dir_path)
    base.mkdir(parents=True, exist_ok=True)
    (base / "users.json").write_text(json.dumps(users, indent=2))
    results_dir = base / "results"
    results_dir.mkdir(exist_ok=True)
    for token, data in sorted(results.items()):
        (results_dir / f"{token}.json").write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Produce an anonymized version of the annotation export. "
            "Original tokens/user_ids/names are replaced with deterministic "
            "pseudonyms; free-text fields are redacted by default."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/anonymize_data.py exported.zip -o anonymized.zip\n"
            "  python scripts/anonymize_data.py data/ -o anon_data/\n"
            "  python scripts/anonymize_data.py exported.zip -o anon.zip "
            "--mapping-out mapping.json\n"
        ),
    )
    parser.add_argument(
        "input_path", help="Path to exported ZIP file or extracted directory."
    )
    parser.add_argument(
        "-o", "--output", required=True,
        help="Output path. Ends in .zip for a ZIP, otherwise a directory.",
    )
    parser.add_argument(
        "--mapping-out",
        help=(
            "Write the original->pseudonym mapping to this JSON path. "
            "Treat this file as SENSITIVE — it contains PII."
        ),
    )
    parser.add_argument(
        "--keep-test",
        action="store_true",
        help="Include test annotators in the output (excluded by default).",
    )
    parser.add_argument(
        "--redact-free-text",
        action="store_true",
        help=(
            "Redact pre_task_answers and feedback content. "
            "By default these are preserved — opt in if free-text fields may contain PII."
        ),
    )
    parser.add_argument(
        "--redact-queries",
        action="store_true",
        help="Replace each annotation's query text with [REDACTED].",
    )
    parser.add_argument(
        "--truncate-timestamps",
        action="store_true",
        help="Truncate timestamps to YYYY-MM-DD (drops time-of-day).",
    )
    args = parser.parse_args()

    users, results = load_export(args.input_path)
    if not users and not results:
        sys.exit("Error: no users.json or result files found in input.")

    pmap = build_pseudonym_map(users, results, keep_test=args.keep_test)
    if not pmap["tokens"]:
        sys.exit(
            "Error: no annotators to anonymize "
            "(all were filtered out as test users; use --keep-test to include them)."
        )

    users_out = anonymize_users(users, pmap)
    results_out = {}
    skipped = 0
    for token, data in results.items():
        new_data = anonymize_result(
            data, pmap,
            redact_free_text=args.redact_free_text,
            redact_queries=args.redact_queries,
            truncate_timestamps=args.truncate_timestamps,
        )
        if new_data is None:
            skipped += 1
            continue
        results_out[new_data["token"]] = new_data

    write_output(users_out, results_out, args.output)

    if args.mapping_out:
        Path(args.mapping_out).write_text(json.dumps(pmap, indent=2, sort_keys=True))

    print(f"Anonymized {len(users_out)} annotators, {len(results_out)} result files.")
    if skipped:
        print(f"Skipped {skipped} result file(s) for filtered/missing tokens.")
    print(f"Output written to: {args.output}")
    if args.mapping_out:
        print(f"Mapping written to: {args.mapping_out}  (treat as SENSITIVE)")

    # Helpful pointers
    print()
    print("Redaction summary:")
    print(f"  free-text fields:    {'redacted' if args.redact_free_text else 'kept'}")
    print(f"  query text:          {'redacted' if args.redact_queries else 'kept'}")
    print(f"  timestamps:          {'truncated to date' if args.truncate_timestamps else 'kept'}")
    print(f"  test annotators:     {'included' if args.keep_test else 'excluded'}")


if __name__ == "__main__":
    main()
