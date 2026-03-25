"""
create_users.py — Generate annotator tokens and populate data/users.json

Usage:
    python scripts/create_users.py --count 5 --queries 3
    python scripts/create_users.py --add --name "Jane Doe" --queries 4
    python scripts/create_users.py --list
"""

import argparse
import json
import secrets
import string
import sys
from pathlib import Path

USERS_FILE = Path("data/users.json")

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
                    "Science enthusiast (non-professional)"
                    ]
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


def generate_token(prefix: str = "annotator") -> str:
    alphabet = string.ascii_lowercase + string.digits
    suffix = "".join(secrets.choice(alphabet) for _ in range(8))
    return f"{prefix}-{suffix}"


def load_users() -> dict:
    if USERS_FILE.exists():
        with open(USERS_FILE) as f:
            return json.load(f)
    return {}


def save_users(users: dict) -> None:
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


def add_user(users: dict, name: str, num_queries: int, questions: list) -> str:
    token = generate_token()
    # Ensure uniqueness
    while token in users:
        token = generate_token()
    user_num = len(users) + 1
    users[token] = {
        "user_id": f"user_{user_num:03d}",
        "name": name,
        "num_queries": num_queries,
        "pre_task_questions": questions,
    }
    return token


def main():
    parser = argparse.ArgumentParser(description="Manage annotator tokens")
    sub = parser.add_subparsers(dest="command")

    # Generate N users
    gen = sub.add_parser("generate", help="Generate N new annotator tokens")
    gen.add_argument("--count", type=int, default=5, help="Number of users to create")
    gen.add_argument("--queries", type=int, default=3, help="Number of queries per user")

    # Add one user
    add = sub.add_parser("add", help="Add a single annotator")
    add.add_argument("--name", required=True, help="Annotator name")
    add.add_argument("--queries", type=int, default=3, help="Number of queries")

    # List users
    sub.add_parser("list", help="List all annotator tokens")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    users = load_users()

    if args.command == "generate":
        new_tokens = []
        for i in range(args.count):
            token = add_user(users, f"Annotator {len(users) + 1}", args.queries, DEFAULT_QUESTIONS)
            new_tokens.append(token)
        save_users(users)
        print(f"Created {args.count} users:")
        for t in new_tokens:
            print(f"  {t}  ({users[t]['num_queries']} queries)")

    elif args.command == "add":
        token = add_user(users, args.name, args.queries, DEFAULT_QUESTIONS)
        save_users(users)
        print(f"Created user '{args.name}':")
        print(f"  Token:   {token}")
        print(f"  Queries: {args.queries}")

    elif args.command == "list":
        if not users:
            print("No users found.")
        else:
            print(f"{'TOKEN':<35} {'USER_ID':<12} {'NAME':<25} {'QUERIES'}")
            print("-" * 80)
            for token, user in users.items():
                print(f"{token:<35} {user['user_id']:<12} {user['name']:<25} {user['num_queries']}")


if __name__ == "__main__":
    main()
