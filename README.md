# persona-eval-annotation

An annotation platform for evaluating RAG-generated summaries through pairwise tournament comparisons. Annotators log in with unique tokens, answer background questions, submit queries, and rank four summaries per query in a bracket-style tournament (A vs B, C vs D, then winners face off).

## Setup

```bash
pip install -r requirements.txt
```

## Environment Variables

### Required

| Variable | Description |
|----------|-------------|
| `TOGETHER_API_KEY` | API key for [TogetherAI](https://www.together.ai/). Used for summary generation. |

### Optional

| Variable | Default | Description |
|----------|---------|-------------|
| `SEMANTIC_SCHOLAR_API_KEY` | *(none)* | API key for Semantic Scholar. Not required, but recommended for higher rate limits. |
| `OPENALEX_EMAIL` | *(none)* | Email for OpenAlex polite pool (higher rate limits). Only used when `RAG_RETRIEVAL_API=openalex`. |
| `RAG_RETRIEVAL_API` | `semantic_scholar` | Retrieval backend. Set to `openalex` to use the OpenAlex API instead of Semantic Scholar. |
| `RAG_MODEL_1` | `meta-llama/Meta-Llama-3-8B-Instruct-Lite` | First TogetherAI model for summary generation. |
| `RAG_MODEL_2` | `mistralai/Mistral-Small-24B-Instruct-2501` | Second TogetherAI model for summary generation. |
| `RAG_NUM_PAPERS` | `10` | Number of papers to retrieve per query. |
| `ADMIN_PASSWORD` | *(none)* | Password for the admin dashboard. When not set, the dashboard is open (no login required). |
| `DATA_DIR` | `data` | Base directory for `users.json` and `results/`. Set to a mounted volume path (e.g. `/data`) for persistent storage on Railway. |

## Running the Server

```bash
uvicorn app:app --reload --port 8001
```

Then visit `http://localhost:8001`.

## Managing Annotators

Each annotator receives a unique token (no passwords). Tokens and per-user configuration live in `data/users.json`. Users can be added dynamically through the admin dashboard or the CLI — no server restart needed.

### Admin Dashboard

Visit `/admin` to access the dashboard. From here you can:

- **Monitor progress** — see which annotators have completed their queries, which are in progress, and which haven't started
- **Add annotators** — create new users on the fly with the "Add Annotator" button

When `ADMIN_PASSWORD` is set, the dashboard requires login at `/admin/login`. When unset, the dashboard is open (useful for local development).

### CLI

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

## RAG Pipeline

The RAG system (`rag.py`) has two stages:

1. **Retrieval** — Fetches paper abstracts from Semantic Scholar (default) or OpenAlex, controlled by `RAG_RETRIEVAL_API`.
2. **Generation** — Produces 4 summaries using two TogetherAI models, each with two prompt variants:
   - Without user background info
   - With user background info (from pre-task questions)

Labels A–D are randomly shuffled per query so annotators cannot infer which model or variant produced a summary. Model identity, prompt variant, and paper IDs are stored as metadata alongside each annotation.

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
    "role": "Researcher - Graduate (PhD or Master's)",
    "domain": "Machine Learning",
    "info_needs": "..."
  },
  "annotations": [
    {
      "query_index": 0,
      "query": "user query text",
      "summaries": {"A": "...", "B": "...", "C": "...", "D": "..."},
      "metadata": {
        "A": {"model": "meta-llama/Meta-Llama-3-8B-Instruct-Lite", "has_pre_question": false},
        "B": {"model": "mistralai/Mistral-Small-24B-Instruct-2501", "has_pre_question": true}
      },
      "paper_ids": ["abc123", "def456"],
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
rag.py                    RAG pipeline (retrieval + generation)
templates/
  base.html               Shared layout
  start.html              Token login page
  questions.html           Pre-task background questions
  query.html              Query input + tournament UI
  done.html               Completion page
  admin.html              Admin dashboard
  admin_login.html        Admin login page
static/
  style.css               Styles
data/
  users.json              Annotator tokens and configuration
  results/                Per-user JSON and CSV results
scripts/
  create_users.py         CLI for managing annotator tokens
  prepare_data.py         Data preparation for POTATO format
```

## Deployment (Railway)

The app is configured for deployment on [Railway](https://railway.app/) via GitHub integration.

1. Push the repo to GitHub.
2. Create a new project on Railway and connect the GitHub repo.
3. Add environment variables in the Railway dashboard:
   - `TOGETHER_API_KEY` (required)
   - `SECRET_KEY` (recommended — set a random string for production sessions)
   - `ADMIN_PASSWORD` (recommended — protects the admin dashboard)
   - See `.env.example` for the full list of optional variables.
4. Railway will auto-detect the Python app and deploy using the `Procfile`.

**Persistent storage:** Railway's filesystem is ephemeral across redeploys. To persist data, attach a [Railway Volume](https://docs.railway.app/reference/volumes):
1. In your service settings, add a volume with mount path `/data`.
2. Set the `DATA_DIR` environment variable to `/data`.
