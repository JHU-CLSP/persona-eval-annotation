import logging
import os
import random

import requests
from semanticscholar import SemanticScholar
from together import Together

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------

# Lazy-initialise clients to avoid import-time errors (uvloop conflict,
# missing API keys in dev, etc.).
_sch = None
_together = None


def _get_sch() -> SemanticScholar:
    global _sch
    if _sch is None:
        _sch = SemanticScholar(api_key=os.environ.get("SEMANTIC_SCHOLAR_API_KEY"))
    return _sch


def _get_together() -> Together:
    global _together
    if _together is None:
        _together = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
    return _together

# Two models to compare — override via environment variables if desired.
MODEL_1 = os.environ.get("RAG_MODEL_1", "meta-llama/Meta-Llama-3-8B-Instruct-Lite")
MODEL_2 = os.environ.get("RAG_MODEL_2", "mistralai/Mistral-Small-24B-Instruct-2501")

DEFAULT_NUM_PAPERS = int(os.environ.get("RAG_NUM_PAPERS", "10"))

# Retrieval backend: "semantic_scholar" (default) or "openalex"
RETRIEVAL_API = os.environ.get("RAG_RETRIEVAL_API", "semantic_scholar")

OPENALEX_EMAIL = os.environ.get("OPENALEX_EMAIL", "")

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def _search_semantic_scholar(query: str, limit: int) -> list[dict]:
    """Search Semantic Scholar and return paper metadata."""
    logger.info("Searching Semantic Scholar: query=%r, limit=%d", query, limit)
    results = _get_sch().search_paper(
        query,
        limit=limit,
        fields=["paperId", "title", "abstract", "venue", "year"],
    )
    papers = []
    for item in results:
        abstract = item.abstract if item.abstract else "No abstract available."
        papers.append({
            "paperId": item.paperId,
            "title": item.title,
            "abstract": abstract,
            "year": item.year,
            "venue": item.venue,
        })
    logger.info("Retrieved %d papers from Semantic Scholar", len(papers))
    return papers


def _search_openalex(query: str, limit: int) -> list[dict]:
    """Search OpenAlex and return paper metadata."""
    logger.info("Searching OpenAlex: query=%r, limit=%d", query, limit)
    params = {
        "search": query,
        "per_page": limit,
        "select": "id,title,abstract_inverted_index,primary_location,publication_year",
    }
    if OPENALEX_EMAIL:
        params["mailto"] = OPENALEX_EMAIL
    resp = requests.get("https://api.openalex.org/works", params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    papers = []
    for work in data.get("results", []):
        abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
        venue = ""
        primary = work.get("primary_location") or {}
        source = primary.get("source") or {}
        venue = source.get("display_name", "")

        papers.append({
            "paperId": work.get("id", ""),
            "title": work.get("title", ""),
            "abstract": abstract or "No abstract available.",
            "year": work.get("publication_year"),
            "venue": venue,
        })
    logger.info("Retrieved %d papers from OpenAlex", len(papers))
    return papers


def _reconstruct_abstract(inverted_index: dict | None) -> str:
    """Reconstruct plain text from an OpenAlex abstract_inverted_index."""
    if not inverted_index:
        return ""
    word_positions: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        for pos in positions:
            word_positions.append((pos, word))
    word_positions.sort()
    return " ".join(word for _, word in word_positions)


def get_scientific_papers(query: str, limit: int = DEFAULT_NUM_PAPERS) -> list[dict]:
    """Search for papers using the configured retrieval API."""
    if RETRIEVAL_API == "openalex":
        return _search_openalex(query, limit)
    return _search_semantic_scholar(query, limit)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = "You are a helpful scientific research assistant."

BASE_PROMPT_TEMPLATE = """\
Use the following paper abstracts to answer the user's query. \
Summarize the key findings related to the query. \
Use in-text citations like [1], [2] based on the sources provided and only include sources that are relevant to the query. \
If the context doesn't contain enough information, state that. \
Format your answer in a maximum of 3 paragraphs with paragraph headers. \
Do not use bullet points or lists. \

Query: {query}

Context from scientific papers:
{context}"""

PRE_QUESTION_SECTION_TEMPLATE = """
The user who is asking this query has provided the following background information about themselves:
{pre_question_text}

Tailor your summary to be most useful given the user's background."""


def _format_papers(papers: list[dict]) -> str:
    parts = []
    for i, p in enumerate(papers, 1):
        parts.append(
            f"Source [{i}]: {p['title']} ({p.get('year', 'n/a')})\n"
            f"Abstract: {p['abstract']}"
        )
    return "\n\n".join(parts)


def _format_pre_question_info(pre_question_info: dict) -> str:
    """Format pre-task answers into readable text."""
    lines = []
    for key, value in pre_question_info.items():
        label = key.replace("_", " ").title()
        lines.append(f"- {label}: {value}")
    return "\n".join(lines)


def _build_prompt(
    query: str,
    papers: list[dict],
    pre_question_info: dict | None = None,
) -> str:
    context = _format_papers(papers)
    prompt = BASE_PROMPT_TEMPLATE.format(query=query, context=context)
    if pre_question_info:
        pq_text = _format_pre_question_info(pre_question_info)
        prompt += PRE_QUESTION_SECTION_TEMPLATE.format(pre_question_text=pq_text)
    return prompt


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_summary(
    query: str,
    papers: list[dict],
    model: str,
    pre_question_info: dict | None = None,
) -> str:
    """Generate a single summary using a TogetherAI model."""
    has_pq = pre_question_info is not None
    logger.info("Generating summary: model=%s, has_pre_question=%s", model, has_pq)
    user_prompt = _build_prompt(query, papers, pre_question_info)
    response = _get_together().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    usage = response.usage
    logger.info(
        "Summary generated: model=%s, prompt_tokens=%d, completion_tokens=%d",
        model,
        usage.prompt_tokens,
        usage.completion_tokens,
    )
    return response.choices[0].message.content


def generate_all_summaries(
    query: str,
    papers: list[dict],
    pre_question_info: dict | None = None,
) -> dict:
    """Generate 4 summaries (2 models × 2 prompt variants) and return them
    with randomised label assignment.

    Returns a dict with:
      - "summaries": {"A": str, "B": str, "C": str, "D": str}
      - "metadata": mapping from label to {"model": str, "has_pre_question": bool}
    """
    # Remove any questions marks for the api call
    query = query.strip().replace("?", "")

    # Generate the four variants
    variants = [
        {"model": MODEL_1, "has_pre_question": False},
        {"model": MODEL_1, "has_pre_question": True},
        {"model": MODEL_2, "has_pre_question": False},
        {"model": MODEL_2, "has_pre_question": True},
    ]

    logger.info(
        "Generating all summaries: query=%r, num_papers=%d, has_pre_question=%s",
        query,
        len(papers),
        pre_question_info is not None,
    )

    summaries_list = []
    for v in variants:
        pq = pre_question_info if v["has_pre_question"] else None
        text = generate_summary(query, papers, v["model"], pq)
        summaries_list.append(text)

    # Randomise label assignment so annotators can't guess which is which
    indices = list(range(4))
    random.shuffle(indices)
    labels = ["A", "B", "C", "D"]

    summaries = {}
    metadata = {}
    for label, idx in zip(labels, indices):
        summaries[label] = summaries_list[idx]
        metadata[label] = {
            "model": variants[idx]["model"],
            "has_pre_question": variants[idx]["has_pre_question"],
        }

    paper_ids = [p["paperId"] for p in papers]
    sources = [
        {"title": p["title"], "abstract": p["abstract"], "year": p.get("year")}
        for p in papers
    ]
    logger.info(
        "Label assignment: %s",
        {label: f"{meta['model']} (pq={meta['has_pre_question']})" for label, meta in metadata.items()},
    )
    return {"summaries": summaries, "metadata": metadata, "paper_ids": paper_ids, "sources": sources}
