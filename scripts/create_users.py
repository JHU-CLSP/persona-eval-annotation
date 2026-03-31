"""
create_users.py — Generate annotator tokens and populate the database.

Requires DATABASE_URL environment variable to be set.

Usage:
    python scripts/create_users.py generate --count 5 --queries 3
    python scripts/create_users.py add --name "Jane Doe" --queries 4
    python scripts/create_users.py list
"""

import argparse
import secrets
import string
import sys
from pathlib import Path

# Add project root to path so we can import database module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database import init_db, add_user, load_users, user_exists

DEFAULT_QUESTIONS = [
    {
        "id": "role",
        "type": "radio",
        "text": "What best describes your current role?",
        "options": [
            "Researcher - Post graduate (Post-doc, professor, etc.)",
            "Researcher - Graduate (PhD or Master's)",
            "Practitioner of science (doctor, nurse, engineer, etc.)",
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
        "id": "role_desc",
        "type": "textarea",
        "text": "What do you do in your role?",
        "placeholder": "e.g., I run clinical trials, I do bench research, I analyze data, I write papers, I read papers, etc.",
    },
    {
        "id": "info_needs",
        "type": "textarea",
        "text": "What kind of information do you regularly need to look up or stay current on?",
        "placeholder": "e.g., I regularly look up drug interactions, recent FDA approvals, and trial methodology papers.",
    },
]


def generate_token(prefix: str = "annotator") -> str:
    alphabet = string.ascii_lowercase + string.digits
    suffix = "".join(secrets.choice(alphabet) for _ in range(8))
    return f"{prefix}-{suffix}"


def main():
    parser = argparse.ArgumentParser(description="Manage annotator tokens")
    sub = parser.add_subparsers(dest="command")

    # Generate N users
    gen = sub.add_parser("generate", help="Generate N new annotator tokens")
    gen.add_argument("--count", type=int, default=5, help="Number of users to create")
    gen.add_argument("--queries", type=int, default=3, help="Number of queries per user")

    # Add one user
    add_cmd = sub.add_parser("add", help="Add a single annotator")
    add_cmd.add_argument("--name", required=True, help="Annotator name")
    add_cmd.add_argument("--queries", type=int, default=3, help="Number of queries")

    # List users
    sub.add_parser("list", help="List all annotator tokens")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    init_db()
    users = load_users()

    if args.command == "generate":
        new_tokens = []
        for i in range(args.count):
            token = generate_token()
            while user_exists(token):
                token = generate_token()
            user_num = len(users) + len(new_tokens) + 1
            name = f"Annotator {user_num}"
            add_user(token, f"user_{user_num:03d}", name, args.queries, DEFAULT_QUESTIONS)
            new_tokens.append((token, args.queries))
        print(f"Created {args.count} users:")
        for t, q in new_tokens:
            print(f"  {t}  ({q} queries)")

    elif args.command == "add":
        token = generate_token()
        while user_exists(token):
            token = generate_token()
        user_num = len(users) + 1
        add_user(token, f"user_{user_num:03d}", args.name, args.queries, DEFAULT_QUESTIONS)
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
