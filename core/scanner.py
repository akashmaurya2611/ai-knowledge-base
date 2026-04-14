"""
scanner.py — Walks a local directory and stores file metadata in SQLite.
Run directly:  python core/scanner.py
Or call scan_directory() from app.py routes.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Add project root to sys.path when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.database import FileRecord, get_session, init_db

SUPPORTED_EXTENSIONS = {".pdf", ".py", ".cpp", ".docx", ".txt"}


def scan_directory(root_path: str) -> dict:
    """
    Walk root_path recursively and upsert file metadata into SQLite.

    Returns:
        dict with 'added', 'updated', 'skipped' counts and 'errors' list.
    """
    init_db()
    session = get_session()

    stats = {"added": 0, "updated": 0, "skipped": 0, "errors": []}

    try:
        for dirpath, _dirs, filenames in os.walk(root_path):
            for filename in filenames:
                ext = Path(filename).suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    stats["skipped"] += 1
                    continue

                abs_path = os.path.abspath(os.path.join(dirpath, filename))
                try:
                    size_kb = os.path.getsize(abs_path) / 1024.0
                except OSError as e:
                    stats["errors"].append(f"Cannot stat {abs_path}: {e}")
                    continue

                existing = session.query(FileRecord).filter_by(path=abs_path).first()

                if existing:
                    existing.size_kb = size_kb
                    stats["updated"] += 1
                else:
                    record = FileRecord(
                        name=filename,
                        path=abs_path,
                        extension=ext,
                        size_kb=size_kb,
                    )
                    session.add(record)
                    stats["added"] += 1

        session.commit()
    except Exception as e:
        session.rollback()
        stats["errors"].append(str(e))
    finally:
        session.close()

    return stats


def search_files(query: str, limit: int = 50) -> list[dict]:
    """Search file records by name (case-insensitive substring match)."""
    session = get_session()
    try:
        records = (
            session.query(FileRecord)
            .filter(FileRecord.name.ilike(f"%{query}%"))
            .limit(limit)
            .all()
        )
        return [r.to_dict() for r in records]
    finally:
        session.close()


def get_files_by_ids(file_ids: list[int]) -> list[FileRecord]:
    """Fetch FileRecord objects for a list of IDs."""
    session = get_session()
    try:
        return session.query(FileRecord).filter(FileRecord.id.in_(file_ids)).all()
    finally:
        session.close()


def mark_indexed(file_ids: list[int], indexed: bool = True):
    """Update is_indexed flag for given file IDs."""
    session = get_session()
    try:
        session.query(FileRecord).filter(FileRecord.id.in_(file_ids)).update(
            {"is_indexed": indexed}, synchronize_session="fetch"
        )
        session.commit()
    finally:
        session.close()


# ── Run standalone ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = os.getenv("PATH_TO_DOCS", "C:/Users/Akash/Documents/College")
    print(f"Scanning: {root}")
    result = scan_directory(root)
    print(
        f"Done — Added: {result['added']}, Updated: {result['updated']}, "
        f"Skipped: {result['skipped']}, Errors: {len(result['errors'])}"
    )
    if result["errors"]:
        for err in result["errors"]:
            print(f"  ERROR: {err}")