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
# Statistical tests
# ---------------------------------------------------------------------------


def binom_test(wins: int, total: int, null_p: float = 0.5) -> dict:
    """Two-sided exact binomial test with Clopper-Pearson 95% CI.

    Tests H0: true win rate == null_p. Returns p-value and the exact
    confidence interval on the observed proportion. Note: this treats every
    comparison as an independent Bernoulli trial; with repeated measures per
    annotator the p-value is anti-conservative (too small).
    """
    if total <= 0:
        return {
            "wins": wins, "n": total, "rate": 0.0, "null_p": null_p,
            "p_value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
        }
    try:
        from scipy.stats import binomtest
        bt = binomtest(k=wins, n=total, p=null_p, alternative="two-sided")
        ci = bt.proportion_ci(confidence_level=0.95, method="exact")
        return {
            "wins": wins,
            "n": total,
            "rate": wins / total,
            "null_p": null_p,
            "p_value": float(bt.pvalue),
            "ci_low": float(ci.low),
            "ci_high": float(ci.high),
        }
    except ImportError:
        return {
            "wins": wins, "n": total, "rate": wins / total, "null_p": null_p,
            "p_value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
            "error": "scipy not available — install scipy for binomial tests",
        }


def cluster_bootstrap(
    rows: list,
    null_p: float = 0.5,
    n_iter: int = 5000,
    seed: int = 42,
) -> dict:
    """Cluster bootstrap a binary rate, resampling annotators with replacement.

    `rows` is a list of (annotator_id, outcome) tuples where outcome is 0 or 1.
    Returns the observed rate, a percentile 95% CI, and a two-sided p-value
    against `null_p` computed from the bootstrap distribution.

    This is the cluster analog of the binomial test: it accounts for the fact
    that multiple rows from the same annotator are not independent draws.
    """
    if not rows:
        return {
            "n_rows": 0, "n_annotators": 0, "observed_rate": 0.0, "null_p": null_p,
            "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan"),
            "n_iter": n_iter,
        }
    try:
        import numpy as np
    except ImportError:
        return {
            "n_rows": len(rows), "n_annotators": 0, "observed_rate": 0.0,
            "null_p": null_p, "ci_low": float("nan"), "ci_high": float("nan"),
            "p_value": float("nan"), "n_iter": n_iter,
            "error": "numpy not available",
        }

    # Aggregate per-annotator wins and counts so each bootstrap iteration is a
    # vectorized sum over sampled annotator indices.
    by_ann: dict[str, list[int]] = {}
    for ann, outcome in rows:
        by_ann.setdefault(ann, []).append(int(outcome))

    annotators = list(by_ann.keys())
    wins_arr = np.array([sum(by_ann[a]) for a in annotators], dtype=np.int64)
    n_arr = np.array([len(by_ann[a]) for a in annotators], dtype=np.int64)
    n_anns = len(annotators)
    total = int(n_arr.sum())
    observed = float(wins_arr.sum()) / total if total else 0.0

    if n_anns < 2 or total == 0:
        # Bootstrap is meaningless with one cluster; degenerate to point estimate.
        return {
            "n_rows": total, "n_annotators": n_anns, "observed_rate": observed,
            "null_p": null_p, "ci_low": float("nan"), "ci_high": float("nan"),
            "p_value": float("nan"), "n_iter": n_iter,
            "warning": "fewer than 2 annotators — bootstrap not meaningful",
        }

    rng = np.random.default_rng(seed)
    boot_rates = np.empty(n_iter)
    for i in range(n_iter):
        idx = rng.integers(0, n_anns, size=n_anns)
        n_i = n_arr[idx].sum()
        boot_rates[i] = wins_arr[idx].sum() / n_i if n_i else 0.0

    ci_low, ci_high = np.percentile(boot_rates, [2.5, 97.5])
    # Two-sided percentile p-value vs null_p
    below = float((boot_rates <= null_p).mean())
    above = float((boot_rates >= null_p).mean())
    p_value = min(1.0, 2 * min(below, above))

    return {
        "n_rows": total,
        "n_annotators": n_anns,
        "observed_rate": observed,
        "null_p": null_p,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p_value),
        "n_iter": n_iter,
    }


def _fmt_sig(test: dict) -> str:
    """Render a test dict as '[ci_low, ci_high] p=X'. Empty if NaN."""
    if not test:
        return ""
    p = test.get("p_value")
    if p is None or (isinstance(p, float) and (p != p)):  # NaN check
        return ""
    return f"[{test['ci_low']:.1%}, {test['ci_high']:.1%}] p={p:.3f}"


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


def compute_personalization_effect(
    annotations: list[dict],
    bootstrap_iter: int = 5000,
    bootstrap_seed: int = 42,
) -> dict:
    """How often personalized vs generic summaries won."""
    results = {}
    all_rows: list[tuple[str, int]] = []
    for round_key in ("round1_ab", "round1_cd", "final"):
        rows: list[tuple[str, int]] = []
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
            annotator = ann.get("token", "")
            pq_won = 1 if meta.get("has_pre_question") else 0
            rows.append((annotator, pq_won))
            all_rows.append((annotator, pq_won))
            if pq_won:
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
            "binom_test": binom_test(pq_wins, decided, null_p=0.5),
            "bootstrap_test": (
                cluster_bootstrap(rows, null_p=0.5, n_iter=bootstrap_iter,
                                  seed=bootstrap_seed)
                if bootstrap_iter else None
            ),
        }
    overall_pq = sum(r["personalized_wins"] for r in results.values())
    overall_n = sum(r["total"] for r in results.values())
    results["overall"] = {
        "personalized_wins": overall_pq,
        "generic_wins": overall_n - overall_pq,
        "total": overall_n,
        "personalized_rate": overall_pq / overall_n if overall_n else 0,
        "binom_test": binom_test(overall_pq, overall_n, null_p=0.5),
        "bootstrap_test": (
            cluster_bootstrap(all_rows, null_p=0.5, n_iter=bootstrap_iter,
                              seed=bootstrap_seed)
            if bootstrap_iter else None
        ),
    }
    return results


def compute_variant_breakdown(
    annotations: list[dict],
    bootstrap_iter: int = 5000,
    bootstrap_seed: int = 42,
) -> dict:
    """Win rates for each (model, has_pre_question) variant.

    Reports raw appearance/win counts (including 'N' picks among the
    appearances), plus binomial and cluster-bootstrap tests against the 50/50
    null computed on *decided* matchups only (excluding 'N' picks, which have
    no winner to attribute).
    """
    # Track wins and appearances per variant
    r1_wins = Counter()
    r1_total = Counter()
    final_wins = Counter()
    final_total = Counter()

    # Per-variant rows for significance testing — decided matchups only.
    # Each row is (annotator, won) where won is 1 if this variant won its
    # matchup in this annotation.
    r1_rows: dict[str, list[tuple[str, int]]] = defaultdict(list)
    final_rows: dict[str, list[tuple[str, int]]] = defaultdict(list)

    for ann in annotations:
        meta = ann.get("metadata", {})
        if not meta:
            continue
        annotator = ann.get("token", "")

        # Round 1 matchups (AB and CD)
        for round_key, labels in [("round1_ab", ("A", "B")),
                                   ("round1_cd", ("C", "D"))]:
            # Count appearances regardless of outcome (matches existing behavior)
            for label in labels:
                if label in meta:
                    r1_total[variant_key(meta[label])] += 1
            winner_label = ann.get(round_key)
            if winner_label and winner_label in meta:
                # Decided matchup — attribute win and add per-variant rows
                for label in labels:
                    if label in meta:
                        vk = variant_key(meta[label])
                        r1_rows[vk].append((annotator, 1 if label == winner_label else 0))
                r1_wins[variant_key(meta[winner_label])] += 1

        # Final
        comp1, comp2 = get_final_competitors(ann)
        for label in (comp1, comp2):
            if label and label in meta:
                final_total[variant_key(meta[label])] += 1
        final_winner = ann.get("final")
        if final_winner and final_winner in meta:
            for label in (comp1, comp2):
                if label and label in meta:
                    vk = variant_key(meta[label])
                    final_rows[vk].append(
                        (annotator, 1 if label == final_winner else 0)
                    )
            final_wins[variant_key(meta[final_winner])] += 1

    def _maybe_bootstrap(rows):
        return (
            cluster_bootstrap(rows, null_p=0.5, n_iter=bootstrap_iter,
                              seed=bootstrap_seed)
            if bootstrap_iter else None
        )

    all_variants = sorted(set(r1_total) | set(final_total))
    breakdown = {}
    for vk in all_variants:
        r1_v = r1_rows.get(vk, [])
        fn_v = final_rows.get(vk, [])
        r1_dec_n = len(r1_v)
        r1_dec_w = sum(w for _, w in r1_v)
        fn_dec_n = len(fn_v)
        fn_dec_w = sum(w for _, w in fn_v)
        breakdown[vk] = {
            "r1_wins": r1_wins.get(vk, 0),
            "r1_appearances": r1_total.get(vk, 0),
            "r1_rate": r1_wins.get(vk, 0) / r1_total[vk] if r1_total.get(vk) else 0,
            "r1_decided": r1_dec_n,
            "r1_decided_wins": r1_dec_w,
            "r1_binom_test": binom_test(r1_dec_w, r1_dec_n, null_p=0.5),
            "r1_bootstrap_test": _maybe_bootstrap(r1_v),
            "final_wins": final_wins.get(vk, 0),
            "final_appearances": final_total.get(vk, 0),
            "final_rate": (
                final_wins.get(vk, 0) / final_total[vk]
                if final_total.get(vk)
                else 0
            ),
            "final_decided": fn_dec_n,
            "final_decided_wins": fn_dec_w,
            "final_binom_test": binom_test(fn_dec_w, fn_dec_n, null_p=0.5),
            "final_bootstrap_test": _maybe_bootstrap(fn_v),
        }
    return breakdown


def compute_head_to_head(
    annotations: list[dict],
    bootstrap_iter: int = 5000,
    bootstrap_seed: int = 42,
) -> dict:
    """Analyze round 1 matchups: same-model (pq vs no-pq) and cross-model (same pq)."""
    same_model = {"pq_wins": 0, "generic_wins": 0, "total": 0}
    same_model_by_model = defaultdict(lambda: {"pq_wins": 0, "generic_wins": 0, "total": 0})
    cross_model = defaultdict(lambda: {"wins": 0, "total": 0})

    # Per-row data for clustered bootstrap: outcome = 1 if the "tested" side won.
    same_model_rows: list[tuple[str, int]] = []
    same_model_rows_by_model: dict[str, list[tuple[str, int]]] = defaultdict(list)
    cross_model_rows: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for ann in annotations:
        meta = ann.get("metadata", {})
        if not meta:
            continue
        annotator = ann.get("token", "")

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

            if winner_label not in meta:
                continue  # "N" or missing

            if model1 == model2 and pq1 != pq2:
                same_model["total"] += 1
                model_short = shorten_model_name(model1)
                same_model_by_model[model_short]["total"] += 1
                winner_meta = meta[winner_label]
                pq_won = 1 if winner_meta.get("has_pre_question") else 0
                if pq_won:
                    same_model["pq_wins"] += 1
                    same_model_by_model[model_short]["pq_wins"] += 1
                else:
                    same_model["generic_wins"] += 1
                    same_model_by_model[model_short]["generic_wins"] += 1
                same_model_rows.append((annotator, pq_won))
                same_model_rows_by_model[model_short].append((annotator, pq_won))

            elif model1 != model2 and pq1 == pq2:
                winner_model = shorten_model_name(meta[winner_label]["model"])
                loser_label = l2 if winner_label == l1 else l1
                loser_model = shorten_model_name(meta[loser_label]["model"])
                matchup = tuple(sorted([winner_model, loser_model]))
                matchup_key = f"{matchup[0]} vs {matchup[1]}"
                cross_model[matchup_key]["total"] += 1
                cross_model[matchup_key].setdefault("by_model", Counter())
                cross_model[matchup_key]["by_model"][winner_model] += 1
                cross_model_rows[matchup_key].append((annotator, winner_model))

    def _maybe_bootstrap(rows, null_p=0.5):
        return (
            cluster_bootstrap(rows, null_p=null_p, n_iter=bootstrap_iter,
                              seed=bootstrap_seed)
            if bootstrap_iter else None
        )

    same_model["binom_test"] = binom_test(
        same_model["pq_wins"], same_model["total"], null_p=0.5
    )
    same_model["bootstrap_test"] = _maybe_bootstrap(same_model_rows)

    same_model_by_model_out = {}
    for m, d in same_model_by_model.items():
        same_model_by_model_out[m] = {
            **d,
            "pq_rate": d["pq_wins"] / d["total"] if d["total"] else 0,
            "generic_rate": d["generic_wins"] / d["total"] if d["total"] else 0,
            "binom_test": binom_test(d["pq_wins"], d["total"], null_p=0.5),
            "bootstrap_test": _maybe_bootstrap(same_model_rows_by_model[m]),
        }

    cross_model_out = {}
    for matchup_key, d in cross_model.items():
        by_model = d.get("by_model", Counter())
        if by_model:
            top_model, top_wins = by_model.most_common(1)[0]
            test = binom_test(top_wins, d["total"], null_p=0.5)
            test["model"] = top_model
            # Bootstrap with outcome=1 iff the top_model won that comparison
            rows = [(ann, 1 if w == top_model else 0)
                    for ann, w in cross_model_rows[matchup_key]]
            boot = _maybe_bootstrap(rows)
            if boot:
                boot["model"] = top_model
        else:
            test = None
            boot = None
        cross_model_out[matchup_key] = {**d, "binom_test": test, "bootstrap_test": boot}

    return {
        "same_model_pq_vs_generic": same_model,
        "same_model_pq_vs_generic_by_model": same_model_by_model_out,
        "cross_model_same_pq": cross_model_out,
    }


def compute_final_bracket_composition(
    annotations: list[dict],
    bootstrap_iter: int = 5000,
    bootstrap_seed: int = 42,
) -> dict:
    """Categorize each final-round matchup by the (model, pq) of the two competitors.

    Matchup keys are canonicalized by sorting the two variant strings so that
    'A vs B' and 'B vs A' bucket together. Each bucket also tracks wins per
    variant and whether the matchup is same-model or cross-model.
    """
    matchups = defaultdict(lambda: {
        "total": 0,
        "same_model": False,
        "wins_by_variant": Counter(),
        "neither": 0,
    })
    # Per-matchup per-row data for bootstrap: (annotator, winning_variant)
    matchup_rows: dict[str, list[tuple[str, str]]] = defaultdict(list)
    total = 0

    for ann in annotations:
        meta = ann.get("metadata", {})
        if not meta:
            continue
        l1, l2 = get_final_competitors(ann)
        if not l1 or not l2 or l1 not in meta or l2 not in meta:
            continue

        m1, m2 = meta[l1], meta[l2]
        v1, v2 = variant_key(m1), variant_key(m2)
        key = " vs ".join(sorted([v1, v2]))
        bucket = matchups[key]
        bucket["total"] += 1
        bucket["same_model"] = m1.get("model", "") == m2.get("model", "")
        total += 1
        annotator = ann.get("token", "")

        final_label = ann.get("final")
        if final_label == "N" or final_label not in meta:
            bucket["neither"] += 1
        else:
            winning_variant = variant_key(meta[final_label])
            bucket["wins_by_variant"][winning_variant] += 1
            matchup_rows[key].append((annotator, winning_variant))

    matchups_out = {}
    for k, d in matchups.items():
        wins_by_variant = dict(d["wins_by_variant"])
        decided = sum(wins_by_variant.values())
        if wins_by_variant:
            top_variant_name, top_wins = max(wins_by_variant.items(), key=lambda kv: kv[1])
            test = binom_test(top_wins, decided, null_p=0.5)
            test["variant"] = top_variant_name
            if bootstrap_iter:
                rows = [(ann, 1 if v == top_variant_name else 0)
                        for ann, v in matchup_rows[k]]
                boot = cluster_bootstrap(rows, null_p=0.5,
                                          n_iter=bootstrap_iter, seed=bootstrap_seed)
                boot["variant"] = top_variant_name
            else:
                boot = None
        else:
            test = None
            boot = None
        matchups_out[k] = {
            "total": d["total"],
            "same_model": d["same_model"],
            "neither": d["neither"],
            "wins_by_variant": wins_by_variant,
            "binom_test": test,
            "bootstrap_test": boot,
        }

    return {"total": total, "matchups": matchups_out}


def _build_pq_vs_generic_rows(annotations: list[dict]) -> list[dict]:
    """Extract one row per personalized-vs-generic comparison across all rounds.

    Each row has: personalized_won (0/1), model_pq, model_generic, round_stage,
    annotator. Same-pq matchups and 'N' (neither) picks are excluded.

    The 'annotator' key uses the token (e.g. 'annotator-abc12345'), which is
    the unique per-annotator identifier. user_id is a separate display label
    that may be empty or duplicated and is not reliable for grouping.
    """
    rows = []
    for ann in annotations:
        meta = ann.get("metadata", {})
        if not meta:
            continue
        annotator = ann.get("token", "")

        round_specs = [
            ("round1_ab", "round1", ("A", "B")),
            ("round1_cd", "round1", ("C", "D")),
            ("final", "final", get_final_competitors(ann)),
        ]
        for round_key, round_stage, (l1, l2) in round_specs:
            if not l1 or not l2 or l1 not in meta or l2 not in meta:
                continue
            m1, m2 = meta[l1], meta[l2]
            pq1 = bool(m1.get("has_pre_question"))
            pq2 = bool(m2.get("has_pre_question"))
            if pq1 == pq2:
                continue  # need exactly one personalized vs one generic
            winner = ann.get(round_key)
            if not winner or winner not in meta:
                continue  # skip "N" or missing

            pq_label, gen_label = (l1, l2) if pq1 else (l2, l1)
            rows.append({
                "personalized_won": int(winner == pq_label),
                "model_pq": shorten_model_name(meta[pq_label]["model"]),
                "model_generic": shorten_model_name(meta[gen_label]["model"]),
                "round_stage": round_stage,
                "annotator": annotator,
            })
    return rows


def compute_personalization_regression(annotations: list[dict]) -> dict:
    """Logistic regression of personalized_won on model identity and round.

    Uses cluster-robust standard errors grouped by annotator (token) to
    address repeated measurements per annotator. The intercept is the log-odds
    of the personalized variant winning at the reference levels of the
    categorical predictors — i.e. the personalization effect after controlling
    for which models were matched up and which round it was.
    """
    try:
        import pandas as pd
        import numpy as np
        import statsmodels.formula.api as smf
    except ImportError as e:
        return {
            "skipped": True,
            "reason": (
                f"Required package not available ({e.name}). "
                "Install with: pip install statsmodels pandas"
            ),
        }

    rows = _build_pq_vs_generic_rows(annotations)
    if not rows:
        return {"skipped": True, "reason": "No personalized-vs-generic comparisons found."}

    df = pd.DataFrame(rows)
    n_obs = len(df)
    n_annotators = df["annotator"].nunique()

    # Need variation in outcome and at least one predictor with >1 level
    if df["personalized_won"].nunique() < 2:
        return {
            "skipped": True,
            "reason": f"Outcome has no variation ({n_obs} rows, all same value).",
        }

    # Drop predictors that have no variation; statsmodels can't fit them
    formula_terms = []
    for col in ("model_pq", "model_generic", "round_stage"):
        if df[col].nunique() > 1:
            formula_terms.append(f"C({col})")
    if not formula_terms:
        return {
            "skipped": True,
            "reason": "No predictors have more than one level; cannot fit regression.",
        }
    formula = "personalized_won ~ " + " + ".join(formula_terms)

    # Fit with progressively more robust fallbacks. The default Newton solver
    # can raise ZeroDivisionError on singular Hessians (sparse cells, near-
    # separation); BFGS is more forgiving. Cluster-robust SEs can also fail
    # with singletons or unbalanced clusters, so we fall back to plain SEs.
    fit_attempts = [
        ("newton + cluster SEs", {"method": "newton", "maxiter": 100,
                                   "cov_type": "cluster",
                                   "cov_kwds": {"groups": df["annotator"].values}}),
        ("bfgs + cluster SEs", {"method": "bfgs", "maxiter": 200,
                                 "cov_type": "cluster",
                                 "cov_kwds": {"groups": df["annotator"].values}}),
        ("bfgs + plain SEs", {"method": "bfgs", "maxiter": 200}),
    ]
    model = smf.logit(formula, data=df)
    result = None
    fit_method_used = None
    last_error = None
    for label, kwargs in fit_attempts:
        try:
            result = model.fit(disp=0, **kwargs)
            fit_method_used = label
            break
        except (ZeroDivisionError, np.linalg.LinAlgError, Exception) as e:
            last_error = f"{type(e).__name__}: {e}"
            continue

    if result is None:
        return {
            "skipped": True,
            "reason": (
                f"Model fit failed after all fallbacks. Last error: {last_error}. "
                f"This often indicates sparse cells or near-perfect separation; "
                f"check whether some (model_pq, model_generic, round_stage) "
                f"combinations have very few observations or constant outcomes."
            ),
        }

    params = result.params
    bse = result.bse
    pvals = result.pvalues
    conf = result.conf_int()
    conf.columns = ["ci_low", "ci_high"]

    def _safe_float(v):
        f = float(v)
        return f if np.isfinite(f) else float("nan")

    coefs = []
    for term in params.index:
        se = _safe_float(bse[term])
        z = _safe_float(params[term] / bse[term]) if bse[term] not in (0, None) else float("nan")
        coefs.append({
            "term": term,
            "coef": _safe_float(params[term]),
            "std_err": se,
            "z": z,
            "p_value": _safe_float(pvals[term]),
            "ci_low": _safe_float(conf.loc[term, "ci_low"]),
            "ci_high": _safe_float(conf.loc[term, "ci_high"]),
            "odds_ratio": _safe_float(np.exp(params[term])),
            "or_ci_low": _safe_float(np.exp(conf.loc[term, "ci_low"])),
            "or_ci_high": _safe_float(np.exp(conf.loc[term, "ci_high"])),
        })

    # Baseline reference levels (statsmodels uses first level alphabetically by default
    # for Treatment coding via C()). Capture them so the report is interpretable.
    reference_levels = {
        col: sorted(df[col].unique().tolist())[0]
        for col in ("model_pq", "model_generic", "round_stage")
        if df[col].nunique() > 1
    }

    try:
        pseudo_r2 = _safe_float(result.prsquared)
    except (ZeroDivisionError, ValueError, ZeroDivisionError):
        pseudo_r2 = float("nan")
    try:
        log_lik = _safe_float(result.llf)
    except Exception:
        log_lik = float("nan")

    cov_type = "cluster (by annotator)" if "cluster" in fit_method_used else "plain (non-clustered)"

    return {
        "skipped": False,
        "formula": formula,
        "n_obs": n_obs,
        "n_annotators": n_annotators,
        "personalized_win_rate": float(df["personalized_won"].mean()),
        "reference_levels": reference_levels,
        "coefficients": coefs,
        "pseudo_r2": pseudo_r2,
        "log_likelihood": log_lik,
        "cov_type": cov_type,
        "fit_method": fit_method_used,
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
    final_brackets: dict,
    regression: dict,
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
    w("  (vs. 50/50 null; naive = exact binomial, cluster = bootstrap by annotator)")
    section_rows = [
        ("overall", "Overall"),
        ("final", "Final"),
        ("round1_ab", "Round 1 (A vs B)"),
        ("round1_cd", "Round 1 (C vs D)"),
    ]
    for round_key, label in section_rows:
        d = pq_effect.get(round_key, {})
        total = d.get("total", 0)
        neither = d.get("neither", 0)
        if total:
            pq_w = d["personalized_wins"]
            gen_w = d["generic_wins"]
            pq_r = d["personalized_rate"]
            line = f"  {label + ':':<22} personalized {pq_w}/{total} ({pq_r:.1%})  |  generic {gen_w}/{total} ({1 - pq_r:.1%})"
            if neither:
                line += f"  |  neither: {neither}"
            w(line)
            naive = _fmt_sig(d.get("binom_test", {}))
            clust = _fmt_sig(d.get("bootstrap_test") or {})
            if naive:
                w(f"  {'':<22}   naive   {naive}")
            if clust:
                w(f"  {'':<22}   cluster {clust}")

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

        # Significance tests vs 50/50 null on decided matchups only
        any_tests = any(
            (d.get("r1_binom_test") or {}).get("p_value") == (d.get("r1_binom_test") or {}).get("p_value")
            or (d.get("final_binom_test") or {}).get("p_value") == (d.get("final_binom_test") or {}).get("p_value")
            for d in variant_breakdown.values()
        )
        if any_tests:
            w("")
            w("  Significance tests vs. 50/50 null (decided matchups only):")
            w(f"  {'Variant':<43} {'R1 naive CI/p':<27} {'R1 cluster CI/p':<27}")
            w(f"  {'':<43} {'Fin naive CI/p':<27} {'Fin cluster CI/p':<27}")
            for vk, d in sorted(variant_breakdown.items()):
                r1_n = _fmt_sig(d.get("r1_binom_test") or {})
                r1_c = _fmt_sig(d.get("r1_bootstrap_test") or {})
                fn_n = _fmt_sig(d.get("final_binom_test") or {})
                fn_c = _fmt_sig(d.get("final_bootstrap_test") or {})
                w(f"  {vk:<43} {r1_n:<27} {r1_c:<27}")
                w(f"  {'':<43} {fn_n:<27} {fn_c:<27}")

    # --- Head-to-Head ---
    w("")
    w("--- Round 1 Head-to-Head ---")
    w("  (vs. 50/50 null; naive = exact binomial, cluster = bootstrap by annotator)")
    sm = head_to_head["same_model_pq_vs_generic"]
    if sm["total"]:
        w(f"  Same model (pq vs generic): {sm['total']} matchups")
        w(f"    Personalized won: {sm['pq_wins']}/{sm['total']} ({sm['pq_wins'] / sm['total']:.1%})")
        w(f"    Generic won:      {sm['generic_wins']}/{sm['total']} ({sm['generic_wins'] / sm['total']:.1%})")
        naive = _fmt_sig(sm.get("binom_test", {}))
        clust = _fmt_sig(sm.get("bootstrap_test") or {})
        if naive:
            w(f"      naive   {naive}")
        if clust:
            w(f"      cluster {clust}")

        by_model = head_to_head.get("same_model_pq_vs_generic_by_model", {})
        if by_model:
            w("")
            w("  Per-model breakdown (same-model pq vs generic):")
            w(f"    {'Model':<40} {'PQ Win':>6} {'Tot':>5} {'PQ %':>6}   {'naive CI/p':<26} {'cluster CI/p'}")
            for model, d in sorted(by_model.items()):
                pq_r = d["pq_wins"] / d["total"] if d["total"] else 0
                naive_s = _fmt_sig(d.get("binom_test", {}))
                clust_s = _fmt_sig(d.get("bootstrap_test") or {})
                w(
                    f"    {model:<40} {d['pq_wins']:>6} {d['total']:>5} {pq_r:>6.1%}   "
                    f"{naive_s:<26} {clust_s}"
                )
    else:
        w("  No same-model (pq vs generic) matchups found in round 1.")

    cm = head_to_head["cross_model_same_pq"]
    if cm:
        w("")
        for matchup_key, d in sorted(cm.items()):
            w(f"  Cross-model ({matchup_key}): {d['total']} matchups")
            for model, wins in d.get("by_model", {}).most_common():
                line = f"    {model} won: {wins}/{d['total']} ({wins / d['total']:.1%})"
                w(line)
                bt = d.get("binom_test")
                bb = d.get("bootstrap_test")
                if bt and bt.get("model") == model:
                    naive = _fmt_sig(bt)
                    if naive:
                        w(f"      naive   {naive}")
                if bb and bb.get("model") == model:
                    clust = _fmt_sig(bb)
                    if clust:
                        w(f"      cluster {clust}")
    elif not sm["total"]:
        w("  No cross-model same-pq matchups found in round 1.")

    # --- Final-round bracket composition ---
    w("")
    w("--- Final-Round Bracket Composition ---")
    fb_total = final_brackets.get("total", 0)
    if fb_total:
        w(f"  Total final-round matchups: {fb_total}")
        w("")
        same = [(k, d) for k, d in final_brackets["matchups"].items() if d["same_model"]]
        cross = [(k, d) for k, d in final_brackets["matchups"].items() if not d["same_model"]]

        def _emit_group(title, group):
            if not group:
                return
            w(f"  {title}")
            for matchup, d in sorted(group, key=lambda kv: -kv[1]["total"]):
                share = d["total"] / fb_total
                w(f"    {matchup}")
                w(f"      matchups: {d['total']}/{fb_total} ({share:.1%})")
                wins = d["wins_by_variant"]
                bt = d.get("binom_test")
                bb = d.get("bootstrap_test")
                if wins:
                    decided = sum(wins.values())
                    for variant, wcount in sorted(wins.items(), key=lambda kv: -kv[1]):
                        rate = wcount / decided if decided else 0
                        w(f"      {variant} won: {wcount}/{decided} ({rate:.1%})")
                        if bt and bt.get("variant") == variant:
                            naive = _fmt_sig(bt)
                            if naive:
                                w(f"        naive   {naive}")
                        if bb and bb.get("variant") == variant:
                            clust = _fmt_sig(bb)
                            if clust:
                                w(f"        cluster {clust}")
                if d["neither"]:
                    w(f"      neither: {d['neither']}")

        _emit_group("Same-model matchups:", same)
        if same and cross:
            w("")
        _emit_group("Cross-model matchups:", cross)
    else:
        w("  No final-round matchups with metadata found.")

    # --- Personalization regression ---
    w("")
    w("--- Personalization Logistic Regression ---")
    if regression.get("skipped"):
        w(f"  Skipped: {regression.get('reason', 'unknown reason')}")
    else:
        w(f"  Formula:        {regression['formula']}")
        w(f"  N observations: {regression['n_obs']}  (annotators: {regression['n_annotators']})")
        w(f"  Outcome rate:   personalized won {regression['personalized_win_rate']:.1%} overall")
        w(f"  Pseudo R²:      {regression['pseudo_r2']:.3f}    log-lik: {regression['log_likelihood']:.1f}")
        w(f"  Fit method:     {regression.get('fit_method', '?')}")
        w(f"  SE type:        {regression['cov_type']}")
        refs = regression.get("reference_levels", {})
        if refs:
            ref_str = ", ".join(f"{k}={v}" for k, v in refs.items())
            w(f"  Reference levels (intercept holds these): {ref_str}")
        w("")
        w(f"  {'Term':<40} {'coef':>8} {'SE':>7} {'z':>6} {'p':>7}  {'OR':>6}  {'95% CI (OR)'}")
        for c in regression["coefficients"]:
            w(
                f"  {c['term']:<40} "
                f"{c['coef']:>8.3f} "
                f"{c['std_err']:>7.3f} "
                f"{c['z']:>6.2f} "
                f"{c['p_value']:>7.3f}  "
                f"{c['odds_ratio']:>6.2f}  "
                f"[{c['or_ci_low']:.2f}, {c['or_ci_high']:.2f}]"
            )
        w("")
        w("  Note: the Intercept coefficient (on the logit scale) is the log-odds")
        w("  of the personalized variant winning at the reference levels above —")
        w("  i.e. the personalization effect after controlling for model identity")
        w("  and round. exp(Intercept) = OR is that effect as an odds ratio.")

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
    parser.add_argument(
        "--bootstrap-iter",
        type=int,
        default=5000,
        help="Number of cluster-bootstrap iterations (set 0 to disable). Default: 5000.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=42,
        help="Random seed for cluster bootstrap. Default: 42.",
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
    pq_effect = compute_personalization_effect(
        annotations,
        bootstrap_iter=args.bootstrap_iter,
        bootstrap_seed=args.bootstrap_seed,
    )
    variant_breakdown = compute_variant_breakdown(
        annotations,
        bootstrap_iter=args.bootstrap_iter,
        bootstrap_seed=args.bootstrap_seed,
    )
    head_to_head = compute_head_to_head(
        annotations,
        bootstrap_iter=args.bootstrap_iter,
        bootstrap_seed=args.bootstrap_seed,
    )
    final_brackets = compute_final_bracket_composition(
        annotations,
        bootstrap_iter=args.bootstrap_iter,
        bootstrap_seed=args.bootstrap_seed,
    )
    regression = compute_personalization_regression(annotations)
    timing = compute_timing_stats(annotations)
    per_annotator = compute_per_annotator(users, annotations)

    report = format_report(
        overall, model_wins, pq_effect, variant_breakdown,
        head_to_head, final_brackets, regression, timing, per_annotator,
        verbose=args.verbose,
    )
    print(report)

    if args.output_json:
        summary = {
            "overall": overall,
            "model_win_rates": model_wins,
            "personalization_effect": pq_effect,
            "variant_breakdown": variant_breakdown,
            "head_to_head": head_to_head,
            "final_bracket_composition": final_brackets,
            "personalization_regression": regression,
            "timing": timing,
            "per_annotator": per_annotator,
        }
        with open(args.output_json, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"Summary JSON saved to: {args.output_json}")


if __name__ == "__main__":
    main()
