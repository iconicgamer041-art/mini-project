from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


class DetectionStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL,
                camera_name TEXT NOT NULL DEFAULT '',
                track_id INTEGER,
                occurred_at TEXT NOT NULL,
                confidence REAL NOT NULL,
                x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
                frame_width INTEGER NOT NULL, frame_height INTEGER NOT NULL,
                evidence_path TEXT
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_detections_time ON detections(occurred_at DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_detections_camera ON detections(camera_id, occurred_at DESC)")
            db.execute("""CREATE TABLE IF NOT EXISTS classroom_sessions (
                session_id TEXT PRIMARY KEY, camera_id TEXT NOT NULL, camera_name TEXT NOT NULL DEFAULT '',
                started_at TEXT NOT NULL, paused_at TEXT, ended_at TEXT, paused_total_seconds INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL CHECK(status IN ('active','paused','ended'))
            )""")
            session_columns = {row[1] for row in db.execute("PRAGMA table_info(classroom_sessions)")}
            if "paused_total_seconds" not in session_columns:
                db.execute("ALTER TABLE classroom_sessions ADD COLUMN paused_total_seconds INTEGER NOT NULL DEFAULT 0")
            db.execute("CREATE INDEX IF NOT EXISTS idx_classroom_sessions_started ON classroom_sessions(started_at DESC)")
            db.execute("""CREATE TABLE IF NOT EXISTS classroom_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, observed_at TEXT NOT NULL,
                visible_people_count INTEGER NOT NULL, mean_person_confidence REAL,
                visible_confirmed_phones INTEGER NOT NULL, frame_width INTEGER NOT NULL, frame_height INTEGER NOT NULL,
                visibility_status TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES classroom_sessions(session_id) ON DELETE CASCADE
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_classroom_observations_session ON classroom_observations(session_id, observed_at)")
            columns = {row[1] for row in db.execute("PRAGMA table_info(detections)")}
            if "camera_name" not in columns:
                db.execute("ALTER TABLE detections ADD COLUMN camera_name TEXT NOT NULL DEFAULT ''")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10, check_same_thread=False)
        db.row_factory = sqlite3.Row
        return db

    def add_event(self, camera_id: str, camera_name: str, track_id: int, confidence: float, box: tuple[float, float, float, float], size: tuple[int, int], evidence_path: str | None = None, cooldown_seconds: int = 60) -> int | None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as db:
            cutoff = (datetime.now(timezone.utc) - timedelta(seconds=max(0, cooldown_seconds))).isoformat()
            recent = db.execute("SELECT x1,y1,x2,y2 FROM detections WHERE camera_id=? AND occurred_at>=? ORDER BY occurred_at DESC LIMIT 100", (camera_id, cutoff)).fetchall()
            x1, y1, x2, y2 = box
            area = max(0.0, x2-x1) * max(0.0, y2-y1)
            for row in recent:
                ix1, iy1, ix2, iy2 = max(x1,row[0]), max(y1,row[1]), min(x2,row[2]), min(y2,row[3])
                intersection = max(0.0,ix2-ix1) * max(0.0,iy2-iy1)
                other_area = max(0.0,row[2]-row[0]) * max(0.0,row[3]-row[1])
                union = area + other_area - intersection
                if intersection / max(union,1e-9) >= 0.50:
                    return None
            cur = db.execute("""INSERT INTO detections(camera_id,camera_name,track_id,occurred_at,confidence,x1,y1,x2,y2,frame_width,frame_height,evidence_path)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""", (camera_id, camera_name, track_id, now, confidence, *box, *size, evidence_path))
            return int(cur.lastrowid)

    def set_evidence_path(self, event_id: int, evidence_path: str) -> None:
        with self._lock, self._connect() as db:
            db.execute("UPDATE detections SET evidence_path=? WHERE id=?", (evidence_path, event_id))

    def summary(self, active_cameras: int, visible_detections: int) -> dict[str, Any]:
        today = datetime.now(timezone.utc).date().isoformat()
        with self._lock, self._connect() as db:
            total = db.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
            today_count = db.execute("SELECT COUNT(*) FROM detections WHERE substr(occurred_at,1,10)=?", (today,)).fetchone()[0]
            recent_rows = db.execute("SELECT id,camera_id,camera_name,occurred_at,confidence,evidence_path FROM detections ORDER BY id DESC LIMIT 10").fetchall()
            activity_rows = db.execute("SELECT substr(occurred_at,1,10) AS day,COUNT(*) AS count FROM detections WHERE occurred_at>=? GROUP BY substr(occurred_at,1,10)", ((datetime.now(timezone.utc).date() - timedelta(days=6)).isoformat(),)).fetchall()
        counts = {row["day"]: row["count"] for row in activity_rows}
        today_date = datetime.now(timezone.utc).date()
        activity = [{"date": (today_date-timedelta(days=offset)).isoformat(), "day": (today_date-timedelta(days=offset)).strftime("%a"), "count": counts.get((today_date-timedelta(days=offset)).isoformat(), 0)} for offset in range(6,-1,-1)]
        return {"total_events": total, "today_events": today_count, "active_cameras": active_cameras, "visible_detections": visible_detections, "recent_events": [dict(row) for row in recent_rows], "daily_activity": activity}

    def _filters(self, camera_id: str | None, search: str | None, date_from: str | None, date_to: str | None) -> tuple[str, list[Any]]:
        query = "SELECT id,camera_id,camera_name,track_id,occurred_at,confidence,evidence_path FROM detections"
        params: list[Any] = []
        clauses = []
        if camera_id:
            clauses.append("camera_id=?")
            params.append(camera_id)
        if search:
            clauses.append("(CAST(id AS TEXT) LIKE ? OR camera_name LIKE ? OR camera_id LIKE ?)")
            params.extend([f"%{search}%"] * 3)
        if date_from:
            clauses.append("substr(occurred_at,1,10)>=?")
            params.append(date_from)
        if date_to:
            clauses.append("substr(occurred_at,1,10)<=?")
            params.append(date_to)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        return query, params

    def list_events(self, limit: int = 50, offset: int = 0, camera_id: str | None = None, search: str | None = None, date_from: str | None = None, date_to: str | None = None) -> list[dict[str, Any]]:
        query, params = self._filters(camera_id, search, date_from, date_to)
        query += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._lock, self._connect() as db:
            rows = db.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def count_events(self, camera_id: str | None = None, search: str | None = None, date_from: str | None = None, date_to: str | None = None) -> int:
        query, params = self._filters(camera_id, search, date_from, date_to)
        query = query.replace("SELECT id,camera_id,camera_name,track_id,occurred_at,confidence,evidence_path FROM detections", "SELECT COUNT(*) FROM detections", 1)
        with self._lock, self._connect() as db:
            return int(db.execute(query, params).fetchone()[0])

    def camera_options(self) -> list[dict[str, str]]:
        with self._lock, self._connect() as db:
            rows = db.execute("SELECT camera_id,MAX(camera_name) AS camera_name FROM detections GROUP BY camera_id ORDER BY camera_name").fetchall()
        return [{"camera_id": row["camera_id"], "camera_name": row["camera_name"] or row["camera_id"]} for row in rows]

    def delete_events(self) -> None:
        with self._lock, self._connect() as db:
            db.execute("DELETE FROM detections")

    def events_count(self) -> int:
        with self._lock, self._connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM detections").fetchone()[0])

    def evidence_path(self, event_id: int) -> str | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT evidence_path FROM detections WHERE id=?", (event_id,)).fetchone()
        return str(row[0]) if row and row[0] else None

    def clear_evidence_paths(self) -> None:
        with self._lock, self._connect() as db:
            db.execute("UPDATE detections SET evidence_path=NULL")

    def start_session(self, camera_id: str, camera_name: str) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        session_id = str(uuid.uuid4())
        with self._lock, self._connect() as db:
            active = db.execute("SELECT * FROM classroom_sessions WHERE camera_id=? AND status IN ('active','paused') ORDER BY started_at DESC LIMIT 1", (camera_id,)).fetchone()
            if active:
                raise ValueError("This camera already has an active or paused classroom session.")
            db.execute("INSERT INTO classroom_sessions(session_id,camera_id,camera_name,started_at,status) VALUES(?,?,?,?, 'active')", (session_id, camera_id, camera_name[:128], now))
        return self.session(session_id)

    def session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM classroom_sessions WHERE session_id=?", (session_id,)).fetchone()
        return dict(row) if row else None

    def active_session(self, camera_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM classroom_sessions WHERE camera_id=? AND status='active' ORDER BY started_at DESC LIMIT 1", (camera_id,)).fetchone()
        return dict(row) if row else None

    def current_session(self, camera_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as db:
            row = db.execute("SELECT * FROM classroom_sessions WHERE camera_id=? AND status IN ('active','paused') ORDER BY started_at DESC LIMIT 1", (camera_id,)).fetchone()
        return dict(row) if row else None

    def update_session_status(self, session_id: str, action: str) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as db:
            current = db.execute("SELECT status,paused_at,paused_total_seconds FROM classroom_sessions WHERE session_id=?", (session_id,)).fetchone()
            if not current:
                return None
            if action == "pause" and current["status"] == "active":
                sql, params = "UPDATE classroom_sessions SET status='paused', paused_at=? WHERE session_id=?", (now, session_id)
            elif action == "resume" and current["status"] == "paused":
                paused_for = max(0, int((datetime.fromisoformat(now)-datetime.fromisoformat(current["paused_at"])).total_seconds()))
                sql, params = "UPDATE classroom_sessions SET status='active', paused_at=NULL, paused_total_seconds=paused_total_seconds+? WHERE session_id=?", (paused_for, session_id)
            elif action == "end" and current["status"] in {"active", "paused"}:
                paused_for = max(0, int((datetime.fromisoformat(now)-datetime.fromisoformat(current["paused_at"])).total_seconds())) if current["status"] == "paused" else 0
                sql, params = "UPDATE classroom_sessions SET status='ended', ended_at=?, paused_at=NULL, paused_total_seconds=paused_total_seconds+? WHERE session_id=?", (now, paused_for, session_id)
            else:
                return None
            cur = db.execute(sql, params)
            if cur.rowcount == 0:
                return None
        return self.session(session_id)

    def record_observation(self, session_id: str, people_count: int, mean_person_confidence: float | None,
                           phones_count: int, width: int, height: int) -> bool:
        now = datetime.now(timezone.utc).isoformat()
        visibility = "no_people_detected" if people_count == 0 else "people_detected_camera_coverage_unverified"
        with self._lock, self._connect() as db:
            previous = db.execute("SELECT observed_at FROM classroom_observations WHERE session_id=? ORDER BY id DESC LIMIT 1", (session_id,)).fetchone()
            if previous:
                try:
                    previous_time = datetime.fromisoformat(previous[0])
                    if (datetime.now(timezone.utc) - previous_time).total_seconds() < 5:
                        return False
                except (TypeError, ValueError):
                    pass
            db.execute("""INSERT INTO classroom_observations(session_id,observed_at,visible_people_count,mean_person_confidence,visible_confirmed_phones,frame_width,frame_height,visibility_status)
                VALUES(?,?,?,?,?,?,?,?)""", (session_id, now, people_count, mean_person_confidence, phones_count, width, height, visibility))
        return True

    def _session_report(self, db: sqlite3.Connection, session: sqlite3.Row) -> dict[str, Any]:
        samples = db.execute("SELECT * FROM classroom_observations WHERE session_id=? ORDER BY observed_at", (session["session_id"],)).fetchall()
        people = [int(row["visible_people_count"]) for row in samples]
        confidences = [float(row["mean_person_confidence"]) for row in samples if row["mean_person_confidence"] is not None]
        end = session["ended_at"] or datetime.now(timezone.utc).isoformat()
        phones = db.execute("SELECT COUNT(*) FROM detections WHERE camera_id=? AND occurred_at>=? AND occurred_at<=?", (session["camera_id"], session["started_at"], end)).fetchone()[0]
        timeline = [{"timestamp": row["observed_at"], "visible_people_count": row["visible_people_count"], "visible_confirmed_phones": row["visible_confirmed_phones"], "visibility_status": row["visibility_status"]} for row in samples]
        started = datetime.fromisoformat(session["started_at"])
        ended = datetime.fromisoformat(end)
        active_pause = max(0, int((datetime.now(timezone.utc)-datetime.fromisoformat(session["paused_at"])).total_seconds())) if session["status"] == "paused" and session["paused_at"] else 0
        duration = max(0, int((ended-started).total_seconds()) - int(session["paused_total_seconds"] or 0) - active_pause)
        return {**dict(session), "duration_seconds": duration, "sample_count": len(samples),
            "people_detected_mean": round(sum(people)/len(people), 2) if people else None,
            "people_detected_peak": max(people) if people else None,
            "mean_person_confidence": round(sum(confidences)/len(confidences), 4) if confidences else None,
            "phone_events": int(phones), "timeline": timeline,
            "activity_signals": {
                "teaching_area_orientation": {"status":"unavailable", "count":None, "reason":"No validated head-orientation estimator is configured."},
                "writing": {"status":"unavailable", "count":None, "reason":"No validated writing-activity estimator is configured."},
                "reading": {"status":"unavailable", "count":None, "reason":"No validated reading-activity estimator is configured."},
                "looking_away": {"status":"unavailable", "count":None, "reason":"No validated temporal looking-away estimator is configured."},
                "possible_drowsiness": {"status":"unavailable", "count":None, "reason":"No face/eye landmark temporal estimator is installed; drowsiness is not inferred."},
            },
            "data_quality": {"person_count":"sampled COCO person detections; camera coverage and missed people are not validated", "visibility":"camera-wide count only; no per-person visibility measurements", "video_stored":False}}

    def get_session_report(self, session_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as db:
            session = db.execute("SELECT * FROM classroom_sessions WHERE session_id=?", (session_id,)).fetchone()
            return self._session_report(db, session) if session else None

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as db:
            rows = db.execute("SELECT * FROM classroom_sessions ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
            return [self._session_report(db, row) for row in rows]

    def delete_sessions(self) -> int:
        with self._lock, self._connect() as db:
            count = db.execute("SELECT COUNT(*) FROM classroom_sessions").fetchone()[0]
            db.execute("DELETE FROM classroom_observations")
            db.execute("DELETE FROM classroom_sessions")
        return int(count)

    def delete_session(self, session_id: str) -> bool:
        with self._lock, self._connect() as db:
            db.execute("DELETE FROM classroom_observations WHERE session_id=?", (session_id,))
            cur = db.execute("DELETE FROM classroom_sessions WHERE session_id=?", (session_id,))
            return cur.rowcount > 0
