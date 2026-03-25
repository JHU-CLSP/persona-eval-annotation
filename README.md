# persona-eval-annotation

An annotation platform for evaluating RAG-generated summaries through pairwise tournament comparisons. Annotators log in with unique tokens, answer background questions, submit queries, and rank four summaries per query in a bracket-style tournament (A vs B, C vs D, then winners face off).

## Setup

```bash
pip install -r requirements.txt
```

## Running the Server

```bash
uvicorn app:app --reload --port 8001
```

Then visit `http://localhost:8001`.

## Managing Annotators

Each annotator receives a unique token (no passwords). Tokens and per-user configuration live in `data/users.json`.

**List existing users:**

```bash
python scripts/create_users.py list
```

**Generate multiple users at once:**

```bash
python scripts/create_users.py generate --count 10 --queries 3
```

**Add a single user:**

```bash
python scripts/create_users.py add --name "Jane Doe" --queries 5
```

Share the generated token with the annotator — they enter it on the login page to begin.

## Annotation Workflow

1. **Login** — Annotator enters their token at `/`.
2. **Background questions** — Pre-configured questions (radio, text, textarea) defined per user in `data/users.json`.
3. **Query input** — Annotator types a free-form search query.
4. **RAG summaries** — The system returns 4 summaries (A, B, C, D) for the query.
5. **Tournament** — Annotator compares summaries in a bracket:
   - Round 1A: A vs B → select winner
   - Round 1B: C vs D → select winner
   - Final: the two winners face off
6. **Repeat** — Steps 3–5 repeat for the configured number of queries.
7. **Done** — Results are saved and the annotator sees a completion page.

Progress is saved after each query, so annotators can close and resume later.

## Connecting a Real RAG System

The mock RAG function is in `app.py` (`mock_rag()`). Replace it with your API call:

```python
def mock_rag(query: str) -> dict:
    # Replace with your RAG API call, e.g.:
    # response = requests.post("https://your-rag-api/search", json={"query": query})
    # return response.json()  # must return {"A": "...", "B": "...", "C": "...", "D": "..."}
    ...
```

The function must return a dict with keys `"A"`, `"B"`, `"C"`, `"D"` mapping to summary strings.

## Data Storage

Results are saved as flat files in `data/results/`:

- **`{token}.json`** — Full results including pre-task answers and all annotations with timestamps.
- **`{token}.csv`** — Flat CSV with one row per query annotation.

### JSON structure

```json
{
  "user_id": "user_001",
  "token": "annotator-alpha-001",
  "pre_task_answers": {
    "expertise": "Intermediate",
    "domain": "Science & Technology"
  },
  "annotations": [
    {
      "query_index": 0,
      "query": "user query text",
      "summaries": {"A": "...", "B": "...", "C": "...", "D": "..."},
      "round1_ab": "A",
      "round1_cd": "C",
      "final": "A",
      "timestamp": "2026-03-24T19:18:14.102112Z"
    }
  ],
  "completed": false
}
```

## Customizing Pre-task Questions

Edit the `pre_task_questions` array in `data/users.json`. Supported question types:

| Type       | Description                        |
|------------|------------------------------------|
| `radio`    | Single-select from `options` list  |
| `text`     | Short free-text input              |
| `textarea` | Multi-line free-text input         |

Example:

```json
{
  "id": "expertise",
  "type": "radio",
  "text": "How would you rate your expertise?",
  "options": ["Novice", "Intermediate", "Expert"]
}
```

## Project Structure

```
app.py                    FastAPI application
templates/
  base.html               Shared layout
  start.html              Token login page
  questions.html           Pre-task background questions
  query.html              Query input + tournament UI
  done.html               Completion page
static/
  style.css               Styles
data/
  users.json              Annotator tokens and configuration
  results/                Per-user JSON and CSV results
scripts/
  create_users.py         CLI for managing annotator tokens
  prepare_data.py         Data preparation for POTATO format
```
