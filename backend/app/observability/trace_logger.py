"""SQLite-backed trace persistence for audit logging and analytics."""

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.schemas.response import TraceLog

logger = logging.getLogger(__name__)


class TraceLogger:
    """Persist and retrieve pipeline traces in SQLite."""

    def __init__(self, db_path: str):
        """Initialize trace logger with SQLite database path.

        Args:
            db_path: SQLite connection string (e.g., "sqlite:///data/trace_logs.db")
        """
        # Strip sqlite:/// prefix if present
        self.db_path = db_path.replace("sqlite:///", "") if "sqlite://" in db_path else db_path

        # Ensure parent directory exists
        parent_dir = Path(self.db_path).parent
        parent_dir.mkdir(parents=True, exist_ok=True)

        self.initialize_schema()
        logger.info(f"TraceLogger initialized with database: {self.db_path}")

    def initialize_schema(self) -> None:
        """Create trace_logs table if it does not exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trace_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT UNIQUE NOT NULL,
                timestamp TEXT NOT NULL,
                conversation_id TEXT,
                user_id TEXT,
                user_message TEXT NOT NULL,
                dominant_emotion TEXT NOT NULL,
                emotion_confidence REAL NOT NULL,
                intensity REAL NOT NULL,
                risk_level TEXT NOT NULL,
                model_used TEXT NOT NULL,
                response_text TEXT NOT NULL,
                safety_intervention INTEGER NOT NULL,
                estimated_cost_usd REAL NOT NULL,
                emotion_latency_ms INTEGER NOT NULL,
                memory_latency_ms INTEGER NOT NULL,
                routing_latency_ms INTEGER NOT NULL,
                llm_latency_ms INTEGER NOT NULL,
                total_latency_ms INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        conn.close()

    def save_trace(self, trace: TraceLog) -> None:
        """Persist a trace log to database.

        Args:
            trace: TraceLog object to save.
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            cursor.execute("""
                INSERT INTO trace_logs (
                    request_id, timestamp, conversation_id, user_id, user_message,
                    dominant_emotion, emotion_confidence, intensity, risk_level,
                    model_used, response_text, safety_intervention,
                    estimated_cost_usd, emotion_latency_ms, memory_latency_ms,
                    routing_latency_ms, llm_latency_ms, total_latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trace.request_id,
                trace.timestamp.isoformat(),
                trace.conversation_id,
                trace.user_id,
                trace.user_message,
                trace.dominant_emotion,
                trace.emotion_confidence,
                trace.intensity,
                trace.risk_level,
                trace.model_used,
                trace.response_text,
                1 if trace.safety_intervention else 0,
                trace.estimated_cost_usd,
                trace.emotion_latency_ms,
                trace.memory_latency_ms,
                trace.routing_latency_ms,
                trace.llm_latency_ms,
                trace.total_latency_ms,
            ))

            conn.commit()
            conn.close()
            logger.debug(f"Trace {trace.request_id} saved to database")
        except sqlite3.IntegrityError:
            logger.warning(f"Trace {trace.request_id} already exists in database")
        except Exception as e:
            logger.error(f"Failed to save trace to database: {str(e)}")

    def load_all_traces(self) -> list[TraceLog]:
        """Load all traces from database.

        Returns:
            List of TraceLog objects.
        """
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            cursor.execute("SELECT * FROM trace_logs ORDER BY timestamp DESC")
            rows = cursor.fetchall()
            conn.close()

            traces = []
            for row in rows:
                trace = TraceLog(
                    request_id=row["request_id"],
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    conversation_id=row["conversation_id"],
                    user_id=row["user_id"],
                    user_message=row["user_message"],
                    dominant_emotion=row["dominant_emotion"],
                    emotion_confidence=row["emotion_confidence"],
                    intensity=row["intensity"],
                    risk_level=row["risk_level"],
                    model_used=row["model_used"],
                    response_text=row["response_text"],
                    safety_intervention=bool(row["safety_intervention"]),
                    estimated_cost_usd=row["estimated_cost_usd"],
                    emotion_latency_ms=row["emotion_latency_ms"],
                    memory_latency_ms=row["memory_latency_ms"],
                    routing_latency_ms=row["routing_latency_ms"],
                    llm_latency_ms=row["llm_latency_ms"],
                    total_latency_ms=row["total_latency_ms"],
                )
                traces.append(trace)

            return traces
        except Exception as e:
            logger.error(f"Failed to load traces from database: {str(e)}")
            return []

    def get_summary_stats(self) -> dict:
        """Get aggregated statistics from database.

        Returns:
            Dictionary with counts by emotion, risk level, route, etc.
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Total count
            cursor.execute("SELECT COUNT(*) as count FROM trace_logs")
            total_count = cursor.fetchone()[0]

            # Emotion distribution
            cursor.execute("""
                SELECT dominant_emotion, COUNT(*) as count
                FROM trace_logs
                GROUP BY dominant_emotion
            """)
            emotion_dist = {row[0]: row[1] for row in cursor.fetchall()}

            # Risk distribution
            cursor.execute("""
                SELECT risk_level, COUNT(*) as count
                FROM trace_logs
                GROUP BY risk_level
            """)
            risk_dist = {row[0]: row[1] for row in cursor.fetchall()}

            # Route distribution
            cursor.execute("""
                SELECT model_used, COUNT(*) as count
                FROM trace_logs
                GROUP BY model_used
            """)
            route_dist = {row[0]: row[1] for row in cursor.fetchall()}

            # Safety fallback count
            cursor.execute("SELECT COUNT(*) as count FROM trace_logs WHERE safety_intervention = 1")
            safety_fallbacks = cursor.fetchone()[0]

            # Latency stats (p50, p95, p99)
            cursor.execute("SELECT total_latency_ms FROM trace_logs ORDER BY total_latency_ms")
            latencies = [row[0] for row in cursor.fetchall()]

            def compute_percentiles(values):
                if not values:
                    return {"p50": 0, "p95": 0, "p99": 0}
                sorted_vals = sorted(values)
                return {
                    "p50": int(sorted_vals[int(len(sorted_vals) * 0.50)]),
                    "p95": int(sorted_vals[int(len(sorted_vals) * 0.95)]),
                    "p99": int(sorted_vals[int(len(sorted_vals) * 0.99)]),
                }

            # Total cost
            cursor.execute("SELECT SUM(estimated_cost_usd) FROM trace_logs")
            total_cost = cursor.fetchone()[0] or 0.0

            conn.close()

            return {
                "total_count": total_count,
                "emotion_distribution": emotion_dist,
                "risk_distribution": risk_dist,
                "route_distribution": route_dist,
                "safety_fallbacks": safety_fallbacks,
                "latency_stats": compute_percentiles(latencies),
                "total_cost_usd": round(total_cost, 6),
            }
        except Exception as e:
            logger.error(f"Failed to get summary stats: {str(e)}")
            return {}
