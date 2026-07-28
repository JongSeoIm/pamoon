from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "models" / "plain_cnn1d_config.json"
MODEL_PATH = BASE_DIR / "models" / "plain_cnn1d_embedding.keras"
DB_PATH = BASE_DIR / "data" / "app.db"


def check_json(path: Path) -> tuple[bool, str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            json.load(f)
        return True, "ok"
    except Exception as error:
        return False, str(error)


def check_db(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"

    try:
        with sqlite3.connect(path) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
        missing = {"users", "auth_logs"} - tables
        if missing:
            return False, f"missing tables: {sorted(missing)}"
        return True, "ok"
    except Exception as error:
        return False, str(error)


def main() -> int:
    tensorflow_available = importlib.util.find_spec("tensorflow") is not None
    config_ok, config_message = check_json(CONFIG_PATH)
    db_ok, db_message = check_db(DB_PATH)

    checks = {
        "tensorflow": {
            "ok": tensorflow_available,
            "message": "ok" if tensorflow_available else "pip install -r requirements.txt",
        },
        "embedding_model": {
            "ok": MODEL_PATH.exists(),
            "message": str(MODEL_PATH),
        },
        "config_json": {
            "ok": config_ok,
            "message": config_message,
        },
        "database": {
            "ok": db_ok,
            "message": db_message,
        },
    }

    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if all(item["ok"] for item in checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
