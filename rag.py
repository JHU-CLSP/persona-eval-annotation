import os
import random

from semanticscholar import SemanticScholar
from together import Together

# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------

sch = SemanticScholar(api_key=os.environ.get("SEMANTIC_SCHOLAR_API_KEY"))
together_client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))

# Two models to compare — override via environment variables if desired.
MODEL_1 = os.environ.get("RAG_MODEL_1", "meta-llama/Meta-Llama-3-8B-Instruct-Lite")
MODEL_2 = os.environ.get("RAG_MODEL_2", "mistralai/Mistral-Small-24B-Instruct-2501")

DEFAULT_NUM_PAPERS = int(os.environ.get("RAG_NUM_PAPERS", "10"))

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def get_scientific_papers(query: str, limit: int = DEFAULT_NUM_PAPERS) -> list[dict]:
    """Search Semantic Scholar and return paper metadata."""
    results = sch.search_paper(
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
    return papers


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = "You are a helpful scientific research assistant."

BASE_PROMPT_TEMPLATE = """\
Use the following paper abstracts to answer the user's query. \
Summarize the key findings related to the query. \
Use in-text citations like [1], [2] based on the sources provided. \
If the context doesn't contain enough information, state that.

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
    user_prompt = _build_prompt(query, papers, pre_question_info)
    response = together_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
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
    # Generate the four variants
    variants = [
        {"model": MODEL_1, "has_pre_question": False},
        {"model": MODEL_1, "has_pre_question": True},
        {"model": MODEL_2, "has_pre_question": False},
        {"model": MODEL_2, "has_pre_question": True},
    ]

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
    return {"summaries": summaries, "metadata": metadata, "paper_ids": paper_ids}
