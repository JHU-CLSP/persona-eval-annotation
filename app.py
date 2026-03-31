import logging
import os
import secrets
import string
import time
from datetime import datetime, timezone
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    force=True,
)

_DEBUG_UI_EARLY = os.environ.get("DEBUG_UI", "").lower() in ("1", "true", "yes")
if not _DEBUG_UI_EARLY:
    from rag import generate_all_summaries, get_scientific_papers

from database import (
    init_db,
    get_user,
    load_users,
    add_user,
    count_users,
    user_exists,
    load_result,
    save_result,
    generate_export_zip,
    get_rag_attempts,
    increment_rag_attempts,
)

from fastapi import FastAPI, Request, Response, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired

app = FastAPI()


@app.get("/health")
async def health_check():
    return {"status": "ok"}


app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

SECRET_KEY = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
SESSION_COOKIE = "session_token"
ADMIN_COOKIE = "admin_token"
DEBUG_UI = os.environ.get("DEBUG_UI", "").lower() in ("1", "true", "yes")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "debug" if DEBUG_UI else "")
if not ADMIN_PASSWORD and not DEBUG_UI:
    ADMIN_PASSWORD = os.environ["ADMIN_PASSWORD"]  # will raise if missing
MAX_RAG_ATTEMPTS = int(os.environ.get("MAX_RAG_ATTEMPTS", "3"))

signer = URLSafeTimedSerializer(SECRET_KEY)


log = logging.getLogger(__name__)


@app.on_event("startup")
def startup():
    if DEBUG_UI:
        log.warning("DEBUG_UI is enabled — using mock RAG responses and in-memory SQLite")
    init_db()
    if DEBUG_UI and not user_exists("debug"):
        add_user("debug", "debug_user", "Debug User", 3, DEFAULT_QUESTIONS)
        log.info("DEBUG_UI: created test user with token 'debug'")


@app.get("/healthz")
async def healthz():
    """Lightweight health check for Railway."""
    from database import engine
    from sqlalchemy import text

    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def generate_token(prefix: str = "annotator") -> str:
    alphabet = string.ascii_lowercase + string.digits
    suffix = "".join(secrets.choice(alphabet) for _ in range(8))
    return f"{prefix}-{suffix}"


DEFAULT_QUESTIONS = [
    {
        "id": "role",
        "type": "radio",
        "text": "What best describes your current role?",
        "options": [
            "Researcher - Post graduate (Post-doc, professor, etc.)",
            "Researcher - Graduate (PhD or Master's)",
            "Practitioner of science (doctor, nurse, etc.)",
            "Undergraduate student",
            "Science enthusiast (non-professional)",
        ],
    },
    {
        "id": "domain",
        "type": "textarea",
        "text": "What subject area do you work or study in?",
        "placeholder": "e.g., Molecular biology, cardiology, environmental science, astrophysics",
    },
    {
        "id": "info_needs",
        "type": "textarea",
        "text": "What do you do in your role, and what kind of information do you regularly need to look up or stay current on?",
        "placeholder": "e.g., I run clinical trials and regularly look up drug interactions, recent FDA approvals, and trial methodology papers",
    },
]


def get_session(request: Request) -> Optional[str]:
    """Return the token from the signed session cookie, or None."""
    cookie = request.cookies.get(SESSION_COOKIE)
    if not cookie:
        return None
    try:
        return signer.loads(cookie, max_age=60 * 60 * 24 * 30)  # 30-day session
    except (BadSignature, SignatureExpired):
        return None


def set_session(response: Response, token: str) -> None:
    signed = signer.dumps(token)
    response.set_cookie(SESSION_COOKIE, signed, httponly=True, samesite="lax")


def call_rag(query: str, pre_question_info: dict | None = None) -> dict:
    """Retrieve papers and generate 4 summaries (2 models × 2 prompt variants).

    Returns dict with "summaries" (A-D) and "metadata" (label → model/variant info).
    """
    if DEBUG_UI:
        return _mock_rag(query)
    papers = get_scientific_papers(query)
    if not papers:
        raise HTTPException(status_code=502, detail="No papers found for this query")
    result = generate_all_summaries(query, papers, pre_question_info)
    return result


def _mock_rag(query: str) -> dict:
    """Return fake RAG results for UI testing without calling external APIs."""
    return {
        "summaries": {
            "A": f"**Summary A** for \"{query}\".\n\nThis is a mock summary with a citation [1]. "
                 "It covers the key findings from recent research, including methodological "
                 "advances and their implications for the field [2].",
            "B": f"**Summary B** for \"{query}\".\n\nThis mock summary presents an alternative "
                 "perspective on the topic [1]. The evidence suggests multiple factors contribute "
                 "to the observed outcomes [3].",
            "C": f"**Summary C** for \"{query}\".\n\nA third mock summary focusing on practical "
                 "applications [2]. Recent work has demonstrated promising results in real-world "
                 "settings [1].",
            "D": f"**Summary D** for \"{query}\".\n\nThis final mock summary synthesizes the "
                 "broader literature [3]. Key takeaways include the need for further investigation "
                 "and cross-disciplinary collaboration [2].",
        },
        "metadata": {
            "A": {"model": "mock-model-1", "has_pre_question": False},
            "B": {"model": "mock-model-1", "has_pre_question": True},
            "C": {"model": "mock-model-2", "has_pre_question": False},
            "D": {"model": "mock-model-2", "has_pre_question": True},
        },
        "paper_ids": ["mock-paper-1", "mock-paper-2", "mock-paper-3"],
        "sources": [
            {"title": "Mock Paper One: A Study on Testing", "abstract": "This paper explores mock data generation for UI testing purposes.", "year": 2024},
            {"title": "Mock Paper Two: Advances in Placeholder Research", "abstract": "We present novel approaches to generating realistic placeholder content for annotation platforms.", "year": 2023},
            {"title": "Mock Paper Three: On the Efficacy of Debug Modes", "abstract": "A comprehensive review of debug-mode patterns in web applications and their impact on development velocity.", "year": 2025},
        ],
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    token = get_session(request)
    if token and get_user(token):
        return RedirectResponse("/annotate", status_code=302)
    return templates.TemplateResponse(request, "start.html")


@app.post("/login")
async def login(request: Request, token: str = Form(...)):
    token = token.strip()
    if not get_user(token):
        return templates.TemplateResponse(
            request,
            "start.html",
            {"error": "Invalid token. Please check and try again."},
            status_code=400,
        )
    response = RedirectResponse("/annotate", status_code=302)
    set_session(response, token)
    return response


@app.get("/annotate", response_class=HTMLResponse)
async def annotate(request: Request):
    token = get_session(request)
    if not token:
        return RedirectResponse("/", status_code=302)
    user = get_user(token)
    if not user:
        return RedirectResponse("/", status_code=302)

    result = load_result(token)

    # If intro not yet acknowledged, show intro page
    if not result.get("intro_seen"):
        return templates.TemplateResponse(request, "intro.html", {
            "user": user,
        })

    # If pre-task questions not yet answered, show questions page
    if not result.get("pre_task_answers"):
        return templates.TemplateResponse(request, "questions.html", {
            "user": user,
            "questions": user["pre_task_questions"],
        })

    # Determine current query index
    annotations = result.get("annotations", [])
    query_index = len(annotations)
    num_queries = user["num_queries"]

    if query_index >= num_queries:
        # Mark complete if not already
        if not result.get("completed"):
            result["completed"] = True
            save_result(token, result)
        return RedirectResponse("/done", status_code=302)

    rag_attempts = get_rag_attempts(token, query_index)
    return templates.TemplateResponse(request, "query.html", {
        "user": user,
        "query_index": query_index,
        "num_queries": num_queries,
        "rag_attempts": rag_attempts,
        "max_rag_attempts": MAX_RAG_ATTEMPTS,
    })


@app.post("/acknowledge-intro")
async def acknowledge_intro(request: Request):
    token = get_session(request)
    if not token:
        return RedirectResponse("/", status_code=302)
    user = get_user(token)
    if not user:
        return RedirectResponse("/", status_code=302)
    result = load_result(token)
    result["intro_seen"] = True
    save_result(token, result)
    return RedirectResponse("/annotate", status_code=302)


@app.post("/submit-questions")
async def submit_questions(request: Request):
    token = get_session(request)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    user = get_user(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid token")

    form_data = await request.form()
    answers = {}
    for q in user["pre_task_questions"]:
        qid = q["id"]
        val = form_data.get(qid, "")
        answers[qid] = val

    result = load_result(token)
    if not result:
        result = {
            "user_id": user["user_id"],
            "token": token,
            "pre_task_answers": {},
            "annotations": [],
            "completed": False,
        }
    result["pre_task_answers"] = answers
    save_result(token, result)

    return RedirectResponse("/annotate", status_code=302)


@app.post("/api/rag")
async def rag_endpoint(request: Request):
    token = get_session(request)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    body = await request.json()
    query = body.get("query", "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")

    # Determine current query index
    result = load_result(token)
    query_index = body.get("query_index")
    if query_index is None:
        query_index = len(result.get("annotations", []))

    # Enforce per-query retry limit
    current_attempts = get_rag_attempts(token, query_index)
    if current_attempts >= MAX_RAG_ATTEMPTS:
        return JSONResponse(
            {"detail": "You have used all your attempts for this query. Please evaluate the summaries you have."},
            status_code=429,
        )

    # Load user's pre-task answers to pass to the personalized prompt variants
    pre_question_info = result.get("pre_task_answers")

    start = time.time()
    rag_result = call_rag(query, pre_question_info)
    rag_time_seconds = round(time.time() - start, 2)
    increment_rag_attempts(token, query_index)
    return JSONResponse({
        "summaries": rag_result["summaries"],
        "metadata": rag_result["metadata"],
        "paper_ids": rag_result["paper_ids"],
        "rag_time_seconds": rag_time_seconds,
        "sources": rag_result["sources"],
    })


@app.post("/api/save-annotation")
async def save_annotation(request: Request):
    token = get_session(request)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    user = get_user(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid token")

    body = await request.json()
    required = ["query_index", "query", "summaries", "round1_ab", "round1_cd", "final"]
    for field in required:
        if field not in body:
            raise HTTPException(status_code=400, detail=f"Missing field: {field}")

    result = load_result(token)
    if not result:
        result = {
            "user_id": user["user_id"],
            "token": token,
            "pre_task_answers": {},
            "annotations": [],
            "completed": False,
        }

    annotation = {
        "query_index": body["query_index"],
        "query": body["query"],
        "summaries": body["summaries"],
        "metadata": body.get("metadata", {}),
        "paper_ids": body.get("paper_ids", []),
        "round1_ab": body["round1_ab"],
        "round1_cd": body["round1_cd"],
        "final": body["final"],
        "feedback": body.get("feedback"),
        "page_time_seconds": body.get("page_time_seconds"),
        "rag_time_seconds": body.get("rag_time_seconds"),
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }

    # Update or append (handle re-submissions of same index)
    existing = [a for a in result["annotations"] if a["query_index"] != body["query_index"]]
    existing.append(annotation)
    existing.sort(key=lambda a: a["query_index"])
    result["annotations"] = existing
    save_result(token, result)

    next_index = len(result["annotations"])
    completed = next_index >= user["num_queries"]
    return JSONResponse({"next_index": next_index, "completed": completed})


@app.get("/done", response_class=HTMLResponse)
async def done(request: Request):
    token = get_session(request)
    if not token:
        return RedirectResponse("/", status_code=302)
    user = get_user(token)
    if not user:
        return RedirectResponse("/", status_code=302)
    result = load_result(token)
    return templates.TemplateResponse(request, "done.html", {
        "user": user,
        "num_completed": len(result.get("annotations", [])),
    })


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------

def get_admin_session(request: Request) -> bool:
    """Return True if the request has a valid admin session."""
    cookie = request.cookies.get(ADMIN_COOKIE)
    if not cookie:
        return False
    try:
        data = signer.loads(cookie, max_age=60 * 60 * 24)  # 24-hour session
        return data == "admin"
    except (BadSignature, SignatureExpired):
        return False


@app.get("/admin/login", response_class=HTMLResponse)
async def admin_login_page(request: Request):
    if get_admin_session(request):
        return RedirectResponse("/admin", status_code=302)
    return templates.TemplateResponse(request, "admin_login.html")


@app.post("/admin/login")
async def admin_login(request: Request, password: str = Form(...)):
    if password != ADMIN_PASSWORD:
        return templates.TemplateResponse(
            request,
            "admin_login.html",
            {"error": "Incorrect password."},
            status_code=400,
        )
    response = RedirectResponse("/admin", status_code=302)
    signed = signer.dumps("admin")
    response.set_cookie(ADMIN_COOKIE, signed, httponly=True, samesite="lax")
    return response


@app.get("/admin", response_class=HTMLResponse)
async def admin_dashboard(request: Request):
    if not get_admin_session(request):
        return RedirectResponse("/admin/login", status_code=302)

    users = load_users()

    annotators = []
    completed_users = 0
    in_progress_users = 0
    not_started_users = 0

    for token, user in users.items():
        result = load_result(token)
        completed_queries = len(result.get("annotations", []))
        num_queries = user["num_queries"]
        progress_pct = int(completed_queries / num_queries * 100) if num_queries else 0

        if completed_queries >= num_queries:
            status = "completed"
            completed_users += 1
        elif completed_queries > 0 or result.get("pre_task_answers"):
            status = "in_progress"
            in_progress_users += 1
        else:
            status = "not_started"
            not_started_users += 1

        annotators.append({
            "name": user["name"],
            "token": token,
            "num_queries": num_queries,
            "completed_queries": completed_queries,
            "progress_pct": progress_pct,
            "status": status,
        })

    # Sort: in-progress first, then not started, then completed
    status_order = {"in_progress": 0, "not_started": 1, "completed": 2}
    annotators.sort(key=lambda a: (status_order[a["status"]], a["name"]))

    return templates.TemplateResponse(request, "admin.html", {
        "annotators": annotators,
        "total_users": len(users),
        "completed_users": completed_users,
        "in_progress_users": in_progress_users,
        "not_started_users": not_started_users,
    })


@app.post("/admin/api/add-user")
async def admin_add_user(request: Request):
    if not get_admin_session(request):
        raise HTTPException(status_code=401, detail="Not authenticated")
    body = await request.json()
    name = body.get("name", "").strip()
    num_queries = body.get("num_queries", 3)

    if not name:
        raise HTTPException(status_code=400, detail="Name is required")
    if not isinstance(num_queries, int) or num_queries < 1:
        raise HTTPException(status_code=400, detail="num_queries must be a positive integer")

    token = generate_token()
    while user_exists(token):
        token = generate_token()

    user_num = count_users() + 1
    add_user(token, f"user_{user_num:03d}", name, num_queries, DEFAULT_QUESTIONS)

    return JSONResponse({"token": token, "name": name, "num_queries": num_queries})


@app.get("/admin/export")
async def admin_export(request: Request):
    """Download all results and user config as a ZIP file."""
    if not get_admin_session(request):
        return RedirectResponse("/admin/login", status_code=302)

    buf = generate_export_zip()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename=annotations_{timestamp}.zip"},
    )


@app.post("/logout")
async def logout():
    response = RedirectResponse("/", status_code=302)
    response.delete_cookie(SESSION_COOKIE)
    return response
