import json
import csv
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Optional

from rag import get_scientific_papers, generate_summary

from fastapi import FastAPI, Request, Response, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

SECRET_KEY = "annotation-platform-secret-key-change-in-production"
SESSION_COOKIE = "session_token"
USERS_FILE = Path("data/users.json")
RESULTS_DIR = Path("data/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

signer = URLSafeTimedSerializer(SECRET_KEY)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_users() -> dict:
    with open(USERS_FILE) as f:
        return json.load(f)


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


def load_result(token: str) -> dict:
    path = RESULTS_DIR / f"{token}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def save_result(token: str, data: dict) -> None:
    path = RESULTS_DIR / f"{token}.json"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    _write_csv(token, data)


def _write_csv(token: str, data: dict) -> None:
    path = RESULTS_DIR / f"{token}.csv"
    annotations = data.get("annotations", [])
    if not annotations:
        return
    fieldnames = [
        "user_id", "token", "query_index", "query",
        "summary_a", "summary_b", "summary_c", "summary_d",
        "round1_ab", "round1_cd", "final", "timestamp"
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ann in annotations:
            writer.writerow({
                "user_id": data.get("user_id", ""),
                "token": token,
                "query_index": ann.get("query_index", ""),
                "query": ann.get("query", ""),
                "summary_a": ann.get("summaries", {}).get("A", ""),
                "summary_b": ann.get("summaries", {}).get("B", ""),
                "summary_c": ann.get("summaries", {}).get("C", ""),
                "summary_d": ann.get("summaries", {}).get("D", ""),
                "round1_ab": ann.get("round1_ab", ""),
                "round1_cd": ann.get("round1_cd", ""),
                "final": ann.get("final", ""),
                "timestamp": ann.get("timestamp", ""),
            })


def call_rag_api(query: str) -> dict:
    # --- Execution ---
    retrieved_papers = get_scientific_papers(query)

    if retrieved_papers:
        summary = generate_summary(query, retrieved_papers)
        print("\n--- Research Summary ---\n")
        print(summary)
    else:
        print("No papers found.")

def mock_rag(query: str) -> dict:
    """
    Mock RAG system. Returns 4 distinct summaries for a query.
    Replace this function with a real API call when ready.
    """
    templates_list = [
        (
            "This summary focuses on the core factual elements of '{query}'. "
            "It presents a concise overview of the main topic, highlighting key "
            "data points and established findings in a neutral, objective tone."
        ),
        (
            "Addressing '{query}' from a broader perspective, this summary "
            "synthesizes multiple sources to provide a comprehensive view. "
            "It emphasizes contextual relationships and underlying patterns "
            "that connect the major themes."
        ),
        (
            "This summary distills the essential information about '{query}' "
            "into actionable insights. It prioritizes practical implications "
            "and real-world applications, making complex information accessible "
            "to a general audience."
        ),
        (
            "Examining '{query}' through an analytical lens, this summary "
            "critically evaluates the evidence and presents a nuanced account "
            "of the topic. It acknowledges areas of uncertainty and competing "
            "interpretations where relevant."
        ),
    ]
    labels = ["A", "B", "C", "D"]
    # Shuffle so label assignment varies per query
    shuffled = templates_list[:]
    random.shuffle(shuffled)
    return {
        label: tmpl.format(query=query)
        for label, tmpl in zip(labels, shuffled)
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    token = get_session(request)
    if token:
        users = load_users()
        if token in users:
            return RedirectResponse("/annotate", status_code=302)
    return templates.TemplateResponse(request, "start.html")


@app.post("/login")
async def login(request: Request, token: str = Form(...)):
    users = load_users()
    token = token.strip()
    if token not in users:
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
    users = load_users()
    user = users.get(token)
    if not user:
        return RedirectResponse("/", status_code=302)

    result = load_result(token)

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

    return templates.TemplateResponse(request, "query.html", {
        "user": user,
        "query_index": query_index,
        "num_queries": num_queries,
    })


@app.post("/submit-questions")
async def submit_questions(request: Request):
    token = get_session(request)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    users = load_users()
    user = users.get(token)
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
    summaries = mock_rag(query)
    return JSONResponse({"summaries": summaries})


@app.post("/api/save-annotation")
async def save_annotation(request: Request):
    token = get_session(request)
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")
    users = load_users()
    user = users.get(token)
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
        "round1_ab": body["round1_ab"],
        "round1_cd": body["round1_cd"],
        "final": body["final"],
        "timestamp": datetime.utcnow().isoformat() + "Z",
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
    users = load_users()
    user = users.get(token)
    if not user:
        return RedirectResponse("/", status_code=302)
    result = load_result(token)
    return templates.TemplateResponse(request, "done.html", {
        "user": user,
        "num_completed": len(result.get("annotations", [])),
    })


@app.post("/logout")
async def logout():
    response = RedirectResponse("/", status_code=302)
    response.delete_cookie(SESSION_COOKIE)
    return response
