"""
migrate_json_to_db.py — One-time migration from flat JSON files to PostgreSQL.

Reads data/users.json and data/results/*.json and inserts them into the database.
Requires DATABASE_URL environment variable to be set.

Usage:
    DATABASE_URL=postgresql://... python scripts/migrate_json_to_db.py
"""

import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database import init_db, add_user, save_result, user_exists

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
USERS_FILE = DATA_DIR / "users.json"
RESULTS_DIR = DATA_DIR / "results"


def main():
    init_db()

    # Migrate users
    user_count = 0
    if USERS_FILE.exists():
        with open(USERS_FILE) as f:
            users = json.load(f)
        for token, user in users.items():
            if user_exists(token):
                print(f"  Skipping user {token} (already exists)")
                continue
            add_user(
                token=token,
                user_id=user["user_id"],
                name=user["name"],
                num_queries=user["num_queries"],
                pre_task_questions=user["pre_task_questions"],
            )
            user_count += 1
        print(f"Migrated {user_count} users (skipped {len(users) - user_count})")
    else:
        print("No users.json found, skipping user migration")

    # Migrate results
    result_count = 0
    if RESULTS_DIR.exists():
        for path in sorted(RESULTS_DIR.glob("*.json")):
            with open(path) as f:
                data = json.load(f)
            token = data.get("token", path.stem)
            if not user_exists(token):
                print(f"  Skipping result {token} (user not found)")
                continue
            save_result(token, data)
            result_count += 1
        print(f"Migrated {result_count} results")
    else:
        print("No results directory found, skipping result migration")

    print("Migration complete!")


if __name__ == "__main__":
    main()
