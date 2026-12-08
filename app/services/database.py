import json
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.config import DB_PATH


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_type TEXT NOT NULL,
            title TEXT,
            content TEXT,
            media_path TEXT,
            ela_path TEXT,
            extracted_text TEXT,
            credibility_score REAL NOT NULL,
            verdict TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            ml_score REAL,
            sensationalism_score REAL,
            fact_match_score REAL,
            media_tamper_score REAL,
            flags_json TEXT,
            details_json TEXT,
            created_at TEXT NOT NULL
        );
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS fact_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            claim TEXT NOT NULL UNIQUE,
            verdict TEXT NOT NULL,
            source TEXT NOT NULL,
            category TEXT,
            explanation TEXT,
            url TEXT,
            created_at TEXT NOT NULL
        );
        """
    )

    conn.commit()
    conn.close()


def save_analysis(
    input_type: str,
    title: str,
    content: str,
    credibility_score: float,
    verdict: str,
    risk_level: str,
    ml_score: float = 50.0,
    sensationalism_score: float = 0.0,
    fact_match_score: float = 0.0,
    media_tamper_score: float = 0.0,
    media_path: Optional[str] = None,
    ela_path: Optional[str] = None,
    extracted_text: Optional[str] = None,
    flags: Optional[List[str]] = None,
    details: Optional[Dict[str, Any]] = None,
) -> int:
    conn = get_connection()
    cursor = conn.cursor()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute(
        """
        INSERT INTO analyses (
            input_type, title, content, media_path, ela_path, extracted_text,
            credibility_score, verdict, risk_level, ml_score, sensationalism_score,
            fact_match_score, media_tamper_score, flags_json, details_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            input_type,
            title,
            content,
            media_path,
            ela_path,
            extracted_text,
            credibility_score,
            verdict,
            risk_level,
            ml_score,
            sensationalism_score,
            fact_match_score,
            media_tamper_score,
            json.dumps(flags or []),
            json.dumps(details or {}),
            created_at,
        ),
    )
    analysis_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return int(analysis_id)


def get_recent_analyses(limit: int = 50) -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,))
    rows = cursor.fetchall()
    results = []
    for row in rows:
        item = dict(row)
        item["flags"] = json.loads(item.get("flags_json") or "[]")
        item["details"] = json.loads(item.get("details_json") or "{}")
        results.append(item)
    conn.close()
    return results


def get_analysis_by_id(analysis_id: int) -> Optional[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        return None
    item = dict(row)
    item["flags"] = json.loads(item.get("flags_json") or "[]")
    item["details"] = json.loads(item.get("details_json") or "{}")
    conn.close()
    return item


def upsert_fact_check(
    claim: str,
    verdict: str,
    source: str,
    category: str,
    explanation: str,
    url: str = "",
) -> None:
    conn = get_connection()
    cursor = conn.cursor()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        """
        INSERT OR IGNORE INTO fact_checks (claim, verdict, source, category, explanation, url, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (claim, verdict, source, category, explanation, url, created_at),
    )
    conn.commit()
    conn.close()


def get_all_fact_checks() -> List[Dict[str, Any]]:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM fact_checks ORDER BY id DESC")
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_stats() -> Dict[str, Any]:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM analyses")
    total_scanned = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM analyses WHERE risk_level = 'HIGH'")
    fake_detected = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM analyses WHERE risk_level = 'LOW'")
    verified_count = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM analyses WHERE risk_level = 'MEDIUM'")
    questionable_count = cursor.fetchone()[0]

    cursor.execute("SELECT AVG(credibility_score) FROM analyses")
    avg_raw = cursor.fetchone()[0]
    avg_credibility = round(avg_raw, 1) if avg_raw is not None else 0.0

    cursor.execute("SELECT input_type, COUNT(*) FROM analyses GROUP BY input_type")
    modality_counts = {row[0]: row[1] for row in cursor.fetchall()}

    cursor.execute("SELECT COUNT(*) FROM fact_checks")
    total_fact_checks = cursor.fetchone()[0]

    conn.close()
    return {
        "total_scanned": total_scanned,
        "fake_detected": fake_detected,
        "verified_count": verified_count,
        "questionable_count": questionable_count,
        "avg_credibility": avg_credibility,
        "modality_counts": modality_counts,
        "total_fact_checks": total_fact_checks,
    }
