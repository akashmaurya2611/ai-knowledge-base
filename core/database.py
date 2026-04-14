"""
database.py — SQLAlchemy models and DB helpers for file metadata storage.
"""

import os
from datetime import datetime
from typing import Generator
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from dotenv import load_dotenv

load_dotenv()

DB_PATH = os.getenv("SQLITE_DB_PATH", "./instance/knowledge_base.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

DATABASE_URL = f"sqlite:///{DB_PATH}"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class FileRecord(Base):
    __tablename__ = "file_records"

    id          = Column(Integer, primary_key=True, index=True)
    name        = Column(String, nullable=False)
    path        = Column(String, nullable=False, unique=True)
    extension   = Column(String, nullable=False)
    size_kb     = Column(Float, nullable=False)
    is_indexed  = Column(Boolean, default=False)
    summary     = Column(String, nullable=True)   # ← ADD THIS
    created_at  = Column(DateTime, default=datetime.utcnow)
    updated_at  = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def to_dict(self):
        return {
            "id":         self.id,
            "name":       self.name,
            "path":       self.path,
            "extension":  self.extension,
            "size_kb":    round(self.size_kb, 2),
            "is_indexed": self.is_indexed,
            "summary":    self.summary,             #ADDED THIS
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
def init_db():
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a DB session (use as context manager or dependency)."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_session() -> Session:
    """Return a plain session for direct use."""
    return SessionLocal()