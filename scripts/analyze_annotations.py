#!/usr/bin/env python3
"""
analyze_annotations.py — Analyze exported annotation tournament results.

Reads the admin-exported ZIP (or extracted directory) and computes
win rates, personalization effects, timing statistics, and more.

Usage:
    python scripts/analyze_annotations.py exported_data.zip
    python scripts/analyze_annotations.py data/
    python scripts/analyze_annotations.py exported_data.zip -o results.json -v
"""

import argparse
import json
import os
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Test annotators to exclude from analysis
# ---------------------------------------------------------------------------

TEST_USER_IDS = {
    "user_001",
    "user_002",
    "user_003",
    "user_004",
    "user_005",
    "user_006",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_data(path: str, include_test: bool = False) -> tuple[dict, list[dict]]:
    """Load users and annotations from a ZIP file or extracted directory.

    Returns (users_dict, flat_annotations_list) where each annotation
    is augmented with 'token', 'user_id', and 'pre_task_answers'.
    Test annotators (TEST_USER_IDS) are excluded unless include_test=True.
    """
    if zipfile.is_zipfile(path):
        users, annotations = _load_from_zip(path)
    elif os.path.isdir(path):
        users, annotations = _load_from_dir(path)
    else:
        sys.exit(f"Error: {path} is not a ZIP file or directory")

    if not include_test:
        excluded = {
            token
            for token, info in users.items()
            if info.get("user_id") in TEST_USER_IDS
        }
        if excluded:
            users = {t: u for t, u in users.items() if t not in excluded}
            annotations = [a for a in annotations if a["token"] not in excluded]
            print(f"Excluded {len(excluded)} test annotator(s): {', '.join(sorted(excluded))}")
            print()

    return users, annotations


def _load_from_zip(zip_path: str) -> tuple[dict, list[dict]]:
    users = {}
    annotations = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Load users.json
        if "users.json" in zf.namelist():
            users = json.loads(zf.read("users.json"))

        # Load result files
        for name in zf.namelist():
            if name.startswith("results/") and name.endswith(".json"):
                result = json.loads(zf.read(name))
                _collect_annotations(result, annotations)

    return users, annotations


def _load_from_dir(dir_path: str) -> tuple[dict, list[dict]]:
    users = {}
    annotations = []
    base = Path(dir_path)

    users_file = base / "users.json"
    if users_file.exists():
        users = json.loads(users_file.read_text())

    results_dir = base / "results"
    if results_dir.is_dir():
        for f in sorted(results_dir.glob("*.json")):
            result = json.loads(f.read_text())
            _collect_annotations(result, annotations)
    else:
        # Maybe the directory itself contains result JSON files directly
        for f in sorted(base.glob("*.json")):
            if f.name == "users.json":
                continue
            result = json.loads(f.read_text())
            if "annotations" in result:
                _collect_annotations(result, annotations)

    return users, annotations


def _collect_annotations(result: dict, out: list[dict]):
    """Extract annotations from a result dict, augmenting each with parent info."""
    token = result.get("token", "")
    user_id = result.get("user_id", "")
    pre_task_answers = result.get("pre_task_answers", {})
    for ann in result.get("annotations", []):
        ann["token"] = token
        ann["user_id"] = user_id
        ann["pre_task_answers"] = pre_task_answers
        out.append(ann)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def shorten_model_name(name: str) -> str:
    """'meta-llama/Meta-Llama-3-8B-Instruct-Lite' -> 'Meta-Llama-3-8B-Instruct-Lite'"""
    return name.rsplit("/", 1)[-1] if "/" in name else name


def get_winner_meta(ann: dict, round_key: str) -> Optional[dict]:
    """Return metadata dict for the winner of a given round.

    Returns None if the winner is 'N' (neither/no preference) or missing.
    """
    label = ann.get(round_key)
    meta = ann.get("metadata", {})
    if label and label in meta:
        return meta[label]
    return None


def get_round_labels(round_key: str) -> tuple[str, str]:
    """Return the two competing labels for a round key."""
    if round_key == "round1_ab":
        return ("A", "B")
    elif round_key == "round1_cd":
        return ("C", "D")
    else:
        return ("", "")  # final is dynamic


def get_final_competitors(ann: dict) -> tuple[str, str]:
    """Return the two labels competing in the final."""
    return (ann.get("round1_ab", ""), ann.get("round1_cd", ""))


def variant_key(meta: dict) -> str:
    """Create a display key for a (model, pq) variant."""
    model = shorten_model_name(meta.get("model", "unknown"))
    pq = "personalized" if meta.get("has_pre_question") else "generic"
    return f"{model} ({pq})"


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------


def compute_overall_stats(users: dict, annotations: list[dict]) -> dict:
    total_annotators = len(users)
    tokens_with_annotations = {a["token"] for a in annotations}
    active_annotators = len(tokens_with_annotations)
    total_annotations = len(annotations)

    # Each annotation has up to 3 pairwise comparisons (round1_ab, round1_cd, final)
    total_comparisons = sum(
        1
        for a in annotations
        for round_key in ("round1_ab", "round1_cd", "final")
        if a.get(round_key)
    )

    # Completion: user has annotations >= num_queries
    completed = 0
    for token, user_info in users.items():
        num_queries = user_info.get("num_queries", 3)
        count = sum(1 for a in annotations if a["token"] == token)
        if count >= num_queries:
            completed += 1

    return {
        "total_annotators": total_annotators,
        "active_annotators": active_annotators,
        "total_annotations": total_annotations,
        "total_comparisons": total_comparisons,
        "completed": completed,
        "completion_rate": completed / total_annotators if total_annotators else 0,
    }


def compute_model_win_rates(annotations: list[dict]) -> dict:
    """How often each model won the final round."""
    wins = Counter()
    total = 0
    for ann in annotations:
        meta = get_winner_meta(ann, "final")
        if meta:
            model = shorten_model_name(meta["model"])
            wins[model] += 1
            total += 1
    return {
        "wins": dict(wins),
        "total": total,
        "rates": {m: w / total for m, w in wins.items()} if total else {},
    }


def compute_personalization_effect(annotations: list[dict]) -> dict:
    """How often personalized vs generic summaries won."""
    results = {}
    for round_key in ("round1_ab", "round1_cd", "final"):
        pq_wins = 0
        generic_wins = 0
        neither = 0
        for ann in annotations:
            label = ann.get(round_key)
            if label == "N":
                neither += 1
                continue
            meta = get_winner_meta(ann, round_key)
            if not meta:
                continue
            if meta.get("has_pre_question"):
                pq_wins += 1
            else:
                generic_wins += 1
        decided = pq_wins + generic_wins
        results[round_key] = {
            "personalized_wins": pq_wins,
            "generic_wins": generic_wins,
            "neither": neither,
            "total": decided,
            "personalized_rate": pq_wins / decided if decided else 0,
        }
    return results


def compute_variant_breakdown(annotations: list[dict]) -> dict:
    """Win rates for each (model, has_pre_question) variant."""
    # Track wins and appearances per variant
    r1_wins = Counter()
    r1_total = Counter()
    final_wins = Counter()
    final_total = Counter()

    for ann in annotations:
        meta = ann.get("metadata", {})
        if not meta:
            continue

        # Round 1 AB
        for label in ("A", "B"):
            if label in meta:
                vk = variant_key(meta[label])
                r1_total[vk] += 1
        winner = get_winner_meta(ann, "round1_ab")
        if winner:
            r1_wins[variant_key(winner)] += 1

        # Round 1 CD
        for label in ("C", "D"):
            if label in meta:
                vk = variant_key(meta[label])
                r1_total[vk] += 1
        winner = get_winner_meta(ann, "round1_cd")
        if winner:
            r1_wins[variant_key(winner)] += 1

        # Final
        comp1, comp2 = get_final_competitors(ann)
        for label in (comp1, comp2):
            if label and label in meta:
                final_total[variant_key(meta[label])] += 1
        winner = get_winner_meta(ann, "final")
        if winner:
            final_wins[variant_key(winner)] += 1

    all_variants = sorted(set(r1_total) | set(final_total))
    breakdown = {}
    for vk in all_variants:
        breakdown[vk] = {
            "r1_wins": r1_wins.get(vk, 0),
            "r1_appearances": r1_total.get(vk, 0),
            "r1_rate": r1_wins.get(vk, 0) / r1_total[vk] if r1_total.get(vk) else 0,
            "final_wins": final_wins.get(vk, 0),
            "final_appearances": final_total.get(vk, 0),
            "final_rate": (
                final_wins.get(vk, 0) / final_total[vk]
                if final_total.get(vk)
                else 0
            ),
        }
    return breakdown


def compute_head_to_head(annotations: list[dict]) -> dict:
    """Analyze round 1 matchups: same-model (pq vs no-pq) and cross-model (same pq)."""
    same_model = {"pq_wins": 0, "generic_wins": 0, "total": 0}
    cross_model = defaultdict(lambda: {"wins": 0, "total": 0})  # keyed by model name

    for ann in annotations:
        meta = ann.get("metadata", {})
        if not meta:
            continue

        for round_key, (l1, l2) in [("round1_ab", ("A", "B")), ("round1_cd", ("C", "D"))]:
            if l1 not in meta or l2 not in meta:
                continue
            m1 = meta[l1]
            m2 = meta[l2]
            winner_label = ann.get(round_key)
            if not winner_label:
                continue

            model1 = m1.get("model", "")
            model2 = m2.get("model", "")
            pq1 = m1.get("has_pre_question", False)
            pq2 = m2.get("has_pre_question", False)

            # Skip "N" (neither) picks — no winner to analyze
            if winner_label not in meta:
                continue

            if model1 == model2 and pq1 != pq2:
                # Same model, pq vs no-pq
                same_model["total"] += 1
                winner_meta = meta[winner_label]
                if winner_meta.get("has_pre_question"):
                    same_model["pq_wins"] += 1
                else:
                    same_model["generic_wins"] += 1

            elif model1 != model2 and pq1 == pq2:
                # Cross-model, same pq level
                winner_model = shorten_model_name(meta[winner_label]["model"])
                loser_label = l2 if winner_label == l1 else l1
                loser_model = shorten_model_name(meta[loser_label]["model"])
                matchup = tuple(sorted([winner_model, loser_model]))
                matchup_key = f"{matchup[0]} vs {matchup[1]}"
                cross_model[matchup_key]["total"] += 1
                cross_model[matchup_key].setdefault("by_model", Counter())
                cross_model[matchup_key]["by_model"][winner_model] += 1

    return {
        "same_model_pq_vs_generic": same_model,
        "cross_model_same_pq": dict(cross_model),
    }


def compute_timing_stats(annotations: list[dict]) -> dict:
    page_times = [a["page_time_seconds"] for a in annotations if a.get("page_time_seconds")]
    rag_times = [a["rag_time_seconds"] for a in annotations if a.get("rag_time_seconds")]

    def _stats(values):
        if not values:
            return {"count": 0}
        return {
            "count": len(values),
            "mean": round(statistics.mean(values), 1),
            "median": round(statistics.median(values), 1),
            "stdev": round(statistics.stdev(values), 1) if len(values) > 1 else 0,
            "min": round(min(values), 1),
            "max": round(max(values), 1),
        }

    return {
        "page_time": _stats(page_times),
        "rag_time": _stats(rag_times),
    }


def compute_per_annotator(users: dict, annotations: list[dict]) -> list[dict]:
    """Per-annotator summary."""
    ann_by_token = defaultdict(list)
    for a in annotations:
        ann_by_token[a["token"]].append(a)

    rows = []
    for token, user_info in users.items():
        user_anns = ann_by_token.get(token, [])
        num_queries = user_info.get("num_queries", 3)
        count = len(user_anns)

        # Most-picked variant in finals
        final_variants = Counter()
        for a in user_anns:
            meta = get_winner_meta(a, "final")
            if meta:
                final_variants[variant_key(meta)] += 1

        status = "not_started"
        if count >= num_queries:
            status = "completed"
        elif count > 0:
            status = "in_progress"

        rows.append({
            "token": token,
            "user_id": user_info.get("user_id", ""),
            "name": user_info.get("name", ""),
            "num_queries": num_queries,
            "annotations": count,
            "status": status,
            "top_variant": final_variants.most_common(1)[0][0] if final_variants else "-",
        })

    rows.sort(key=lambda r: r["user_id"])
    return rows


# ---------------------------------------------------------------------------
# Report formatting
# ---------------------------------------------------------------------------


def format_report(
    overall: dict,
    model_wins: dict,
    pq_effect: dict,
    variant_breakdown: dict,
    head_to_head: dict,
    timing: dict,
    per_annotator: list[dict],
    verbose: bool = False,
) -> str:
    lines = []
    w = lines.append

    w("=" * 60)
    w("  Annotation Analysis Report")
    w("=" * 60)

    # --- Overall ---
    w("")
    w("--- Overall Statistics ---")
    w(f"Total annotators:       {overall['total_annotators']}")
    w(f"Active annotators:      {overall['active_annotators']}")
    w(f"Total annotations:      {overall['total_annotations']}")
    w(f"Total comparisons:      {overall['total_comparisons']}")
    comp = overall["completed"]
    tot = overall["total_annotators"]
    rate = overall["completion_rate"]
    w(f"Completed:              {comp}/{tot} ({rate:.1%})")

    # --- Model Win Rates ---
    w("")
    w("--- Model Win Rates (Final Round) ---")
    if model_wins["total"]:
        w(f"{'Model':<45} {'Wins':>5}  {'Total':>5}  {'Rate':>6}")
        for model, wins in sorted(model_wins["wins"].items()):
            rate = model_wins["rates"][model]
            w(f"{model:<45} {wins:>5}  {model_wins['total']:>5}  {rate:>6.1%}")
    else:
        w("No annotations with metadata found.")

    # --- Personalization ---
    w("")
    w("--- Personalization Effect ---")
    for round_key, label in [("final", "Final"), ("round1_ab", "Round 1 (A vs B)"), ("round1_cd", "Round 1 (C vs D)")]:
        d = pq_effect.get(round_key, {})
        total = d.get("total", 0)
        neither = d.get("neither", 0)
        if total:
            pq_w = d["personalized_wins"]
            gen_w = d["generic_wins"]
            pq_r = d["personalized_rate"]
            line = f"  {label + ':':<25} personalized {pq_w}/{total} ({pq_r:.1%})  |  generic {gen_w}/{total} ({1 - pq_r:.1%})"
            if neither:
                line += f"  |  neither: {neither}"
            w(line)

    # --- Variant Breakdown ---
    w("")
    w("--- 4-Variant Breakdown ---")
    if variant_breakdown:
        w(f"{'Variant':<45} {'R1 Win':>6} {'R1 Tot':>6} {'R1 %':>6}  {'Fin Win':>7} {'Fin Tot':>7} {'Fin %':>6}")
        for vk, d in sorted(variant_breakdown.items()):
            w(
                f"{vk:<45} {d['r1_wins']:>6} {d['r1_appearances']:>6} {d['r1_rate']:>6.1%}"
                f"  {d['final_wins']:>7} {d['final_appearances']:>7} {d['final_rate']:>6.1%}"
            )

    # --- Head-to-Head ---
    w("")
    w("--- Round 1 Head-to-Head ---")
    sm = head_to_head["same_model_pq_vs_generic"]
    if sm["total"]:
        w(f"  Same model (pq vs generic): {sm['total']} matchups")
        w(f"    Personalized won: {sm['pq_wins']}/{sm['total']} ({sm['pq_wins'] / sm['total']:.1%})")
        w(f"    Generic won:      {sm['generic_wins']}/{sm['total']} ({sm['generic_wins'] / sm['total']:.1%})")
    else:
        w("  No same-model (pq vs generic) matchups found in round 1.")

    cm = head_to_head["cross_model_same_pq"]
    if cm:
        w("")
        for matchup_key, d in sorted(cm.items()):
            w(f"  Cross-model ({matchup_key}): {d['total']} matchups")
            for model, wins in d.get("by_model", {}).most_common():
                w(f"    {model} won: {wins}/{d['total']} ({wins / d['total']:.1%})")
    elif not sm["total"]:
        w("  No cross-model same-pq matchups found in round 1.")

    # --- Timing ---
    w("")
    w("--- Timing Statistics ---")
    for key, label in [("page_time", "Page time"), ("rag_time", "RAG time")]:
        d = timing[key]
        if d["count"]:
            w(f"  {label + ':':<15} mean={d['mean']}s  median={d['median']}s  stdev={d['stdev']}s  min={d['min']}s  max={d['max']}s  (n={d['count']})")
        else:
            w(f"  {label + ':':<15} no data")

    # --- Per-Annotator ---
    if verbose and per_annotator:
        w("")
        w("--- Per-Annotator Summary ---")
        w(f"{'User ID':<12} {'Name':<20} {'Done':>4}/{'':<4} {'Status':<12} {'Top Variant'}")
        for r in per_annotator:
            w(
                f"{r['user_id']:<12} {r['name']:<20} {r['annotations']:>4}/{r['num_queries']:<4} "
                f"{r['status']:<12} {r['top_variant']}"
            )

    w("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Analyze exported annotation tournament results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples:\n"
        "  python scripts/analyze_annotations.py exported.zip\n"
        "  python scripts/analyze_annotations.py data/ -v\n"
        "  python scripts/analyze_annotations.py exported.zip -o summary.json\n",
    )
    parser.add_argument("input_path", help="Path to exported ZIP file or extracted directory")
    parser.add_argument("-o", "--output-json", help="Save results as JSON to this path")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show per-annotator details")
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Include test annotators (excluded by default)",
    )
    args = parser.parse_args()

    users, annotations = load_data(args.input_path, include_test=args.include_test)

    if not annotations:
        print("No annotations found in the input data.")
        if not users:
            print("No users.json found either. Check the input path.")
        sys.exit(0)

    overall = compute_overall_stats(users, annotations)
    model_wins = compute_model_win_rates(annotations)
    pq_effect = compute_personalization_effect(annotations)
    variant_breakdown = compute_variant_breakdown(annotations)
    head_to_head = compute_head_to_head(annotations)
    timing = compute_timing_stats(annotations)
    per_annotator = compute_per_annotator(users, annotations)

    report = format_report(
        overall, model_wins, pq_effect, variant_breakdown,
        head_to_head, timing, per_annotator, verbose=args.verbose,
    )
    print(report)

    if args.output_json:
        summary = {
            "overall": overall,
            "model_win_rates": model_wins,
            "personalization_effect": pq_effect,
            "variant_breakdown": variant_breakdown,
            "head_to_head": head_to_head,
            "timing": timing,
            "per_annotator": per_annotator,
        }
        with open(args.output_json, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"Summary JSON saved to: {args.output_json}")


if __name__ == "__main__":
    main()
