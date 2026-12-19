"""
SQLite persistence for Rampart security events, metrics, and config audit logs.

All dashboard statistics, trends, and exports read strictly from real
recorded events in SQLite (zero fabricated metrics).
"""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class SecurityEventStore:
    """Thread-safe SQLite store for security events and analytics."""

    def __init__(self, db_path: str = "rampart_audit.db") -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = self._connect()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
            except sqlite3.DatabaseError:
                pass
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS security_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    date_str TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    attack_category TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    triggered_rules TEXT NOT NULL,
                    layer_scores TEXT NOT NULL,
                    forwarded_to_upstream INTEGER NOT NULL,
                    upstream_status INTEGER,
                    latency_ms REAL NOT NULL,
                    output_score REAL DEFAULT 0.0,
                    canary_leaked INTEGER DEFAULT 0,
                    false_positive INTEGER DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_events_ts ON security_events(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_events_decision ON security_events(decision);
                CREATE INDEX IF NOT EXISTS idx_events_date ON security_events(date_str);
                CREATE INDEX IF NOT EXISTS idx_events_reqid ON security_events(request_id);

                CREATE TABLE IF NOT EXISTS config_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    actor TEXT NOT NULL,
                    changes TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def record_event(
        self,
        *,
        request_id: str,
        endpoint: str,
        source_type: str,
        attack_category: str,
        risk_score: float,
        risk_level: str,
        decision: str,
        triggered_rules: list[str],
        layer_scores: dict[str, float],
        forwarded_to_upstream: bool,
        upstream_status: int | None = None,
        latency_ms: float = 0.0,
        output_score: float = 0.0,
        canary_leaked: bool = False,
        timestamp: float | None = None,
    ) -> int:
        ts = timestamp if timestamp is not None else time.time()
        date_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO security_events (
                    timestamp, date_str, request_id, endpoint, source_type,
                    attack_category, risk_score, risk_level, decision,
                    triggered_rules, layer_scores, forwarded_to_upstream,
                    upstream_status, latency_ms, output_score, canary_leaked, false_positive
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    ts,
                    date_str,
                    request_id,
                    endpoint,
                    source_type,
                    attack_category,
                    float(risk_score),
                    str(risk_level).upper(),
                    str(decision).upper(),
                    json.dumps(triggered_rules),
                    json.dumps(layer_scores),
                    1 if forwarded_to_upstream else 0,
                    upstream_status,
                    float(latency_ms),
                    float(output_score),
                    1 if canary_leaked else 0,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def mark_false_positive(self, request_id: str, is_fp: bool = True) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE security_events SET false_positive = ? WHERE request_id = ?",
                (1 if is_fp else 0, request_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def record_config_change(self, actor: str, changes: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO config_audit (timestamp, actor, changes) VALUES (?, ?, ?)",
                (time.time(), actor, json.dumps(changes)),
            )
            self._conn.commit()

    def get_config_history(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, timestamp, actor, changes FROM config_audit ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "timestamp": r["timestamp"],
                "actor": r["actor"],
                "changes": json.loads(r["changes"]),
            }
            for r in rows
        ]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "timestamp": row["timestamp"],
            "date": row["date_str"],
            "request_id": row["request_id"],
            "endpoint": row["endpoint"],
            "source_type": row["source_type"],
            "attack_category": row["attack_category"],
            "risk_score": round(float(row["risk_score"]), 4),
            "risk_level": row["risk_level"],
            "decision": row["decision"],
            "triggered_rules": json.loads(row["triggered_rules"]),
            "layer_scores": json.loads(row["layer_scores"]),
            "forwarded_to_upstream": bool(row["forwarded_to_upstream"]),
            "upstream_status": row["upstream_status"],
            "latency_ms": round(float(row["latency_ms"]), 2),
            "output_score": round(float(row["output_score"]), 4),
            "canary_leaked": bool(row["canary_leaked"]),
            "false_positive": bool(row["false_positive"]),
        }

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN decision = 'ALLOW' THEN 1 ELSE 0 END) AS allowed,
                    SUM(CASE WHEN decision = 'WARN' THEN 1 ELSE 0 END) AS warned,
                    SUM(CASE WHEN decision = 'BLOCK' THEN 1 ELSE 0 END) AS blocked,
                    SUM(CASE WHEN canary_leaked = 1 THEN 1 ELSE 0 END) AS canary_leaks,
                    AVG(latency_ms) AS avg_latency,
                    AVG(risk_score) AS avg_score
                FROM security_events
                """
            ).fetchone()
            recent_rows = self._conn.execute(
                "SELECT decision, risk_score FROM security_events ORDER BY id DESC LIMIT 20"
            ).fetchall()

        total = int(row["total"] or 0)
        allowed = int(row["allowed"] or 0)
        warned = int(row["warned"] or 0)
        blocked = int(row["blocked"] or 0)
        flagged = warned + blocked
        detection_rate = round(flagged / total, 4) if total > 0 else 0.0

        # Current threat level computed strictly from recent real traffic
        if not recent_rows:
            threat_level = "LOW"
        else:
            recent_blocks = sum(1 for r in recent_rows if r["decision"] == "BLOCK")
            recent_avg = sum(float(r["risk_score"]) for r in recent_rows) / len(recent_rows)
            if recent_blocks >= 5 or recent_avg >= 0.60:
                threat_level = "CRITICAL"
            elif recent_blocks >= 2 or recent_avg >= 0.40:
                threat_level = "ELEVATED"
            elif any(r["decision"] in ("WARN", "BLOCK") for r in recent_rows):
                threat_level = "GUARDED"
            else:
                threat_level = "LOW"

        return {
            "total_scanned": total,
            "allowed_requests": allowed,
            "warned_requests": warned,
            "blocked_requests": blocked,
            "detection_rate": detection_rate,
            "current_threat_level": threat_level,
            "canary_leaks": int(row["canary_leaks"] or 0),
            "avg_latency_ms": round(float(row["avg_latency"] or 0.0), 2),
            "avg_risk_score": round(float(row["avg_score"] or 0.0), 4),
        }

    def get_event_by_id(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM security_events WHERE request_id = ? ORDER BY id DESC LIMIT 1",
                (request_id,),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def get_events(
        self,
        *,
        page: int = 1,
        page_size: int = 25,
        search: str | None = None,
        decision: str | None = None,
        source_type: str | None = None,
        category: str | None = None,
        min_score: float | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []

        if decision:
            clauses.append("decision = ?")
            params.append(decision.upper())
        if source_type:
            clauses.append("source_type = ?")
            params.append(source_type)
        if category:
            clauses.append("attack_category = ?")
            params.append(category)
        if min_score is not None:
            clauses.append("risk_score >= ?")
            params.append(float(min_score))
        if date_from:
            clauses.append("date_str >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("date_str <= ?")
            params.append(date_to)
        if search:
            like = f"%{search}%"
            clauses.append(
                "(request_id LIKE ? OR attack_category LIKE ? OR triggered_rules LIKE ? OR source_type LIKE ?)"
            )
            params.extend([like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        offset = max(0, (page - 1) * page_size)

        with self._lock:
            total = int(
                self._conn.execute(
                    f"SELECT COUNT(*) FROM security_events {where_sql}",
                    params,
                ).fetchone()[0]
            )
            rows = self._conn.execute(
                f"""
                SELECT * FROM security_events
                {where_sql}
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()

        return {
            "items": [self._row_to_dict(r) for r in rows],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": max(1, (total + page_size - 1) // page_size),
        }

    def get_metrics(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM security_events ORDER BY id ASC").fetchall()

        attack_dist: dict[str, int] = {}
        bins = {"0.00-0.24": 0, "0.25-0.44": 0, "0.45-0.74": 0, "0.75-1.00": 0}
        daily_map: dict[str, dict[str, int]] = {}
        layer_sums = {
            "heuristic": 0.0,
            "embedding": 0.0,
            "structural": 0.0,
            "source_separation": 0.0,
            "output_check": 0.0,
        }
        layer_triggers = {k: 0 for k in layer_sums}
        fp_count = 0
        flagged_count = 0

        for r in rows:
            cat = r["attack_category"]
            attack_dist[cat] = attack_dist.get(cat, 0) + 1

            sc = float(r["risk_score"])
            if sc < 0.25:
                bins["0.00-0.24"] += 1
            elif sc < 0.45:
                bins["0.25-0.44"] += 1
            elif sc < 0.75:
                bins["0.45-0.74"] += 1
            else:
                bins["0.75-1.00"] += 1

            day = r["date_str"]
            if day not in daily_map:
                daily_map[day] = {"date": day, "total": 0, "allowed": 0, "warned": 0, "blocked": 0}
            daily_map[day]["total"] += 1
            dec = r["decision"]
            if dec == "ALLOW":
                daily_map[day]["allowed"] += 1
            elif dec == "WARN":
                daily_map[day]["warned"] += 1
                flagged_count += 1
            elif dec == "BLOCK":
                daily_map[day]["blocked"] += 1
                flagged_count += 1

            if r["false_positive"]:
                fp_count += 1

            ls = json.loads(r["layer_scores"])
            out_sc = float(r["output_score"] or ls.get("output_check", 0.0))
            ls["output_check"] = out_sc
            for layer_name in layer_sums:
                val = float(ls.get(layer_name, 0.0))
                layer_sums[layer_name] += val
                if val > 0:
                    layer_triggers[layer_name] += 1

        n = len(rows)
        layer_perf = {
            k: {
                "avg_score": round(layer_sums[k] / n, 4) if n > 0 else 0.0,
                "trigger_count": layer_triggers[k],
                "trigger_rate": round(layer_triggers[k] / n, 4) if n > 0 else 0.0,
            }
            for k in layer_sums
        }

        return {
            "total_events": n,
            "attack_distribution": attack_dist,
            "risk_score_distribution": bins,
            "daily_trends": list(daily_map.values())[-30:],
            "layer_performance": layer_perf,
            "false_positive_stats": {
                "marked_false_positives": fp_count,
                "flagged_events": flagged_count,
                "observed_fp_rate": round(fp_count / flagged_count, 4) if flagged_count > 0 else 0.0,
            },
        }

    def export_events_json(
        self,
        limit: int = 1000,
        *,
        search: str | None = None,
        decision: str | None = None,
        source_type: str | None = None,
        category: str | None = None,
        min_score: float | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> str:
        data = self.get_events(
            page=1,
            page_size=limit,
            search=search,
            decision=decision,
            source_type=source_type,
            category=category,
            min_score=min_score,
            date_from=date_from,
            date_to=date_to,
        )["items"]
        return json.dumps({"exported_at": time.time(), "count": len(data), "events": data}, indent=2)

    def export_events_csv(
        self,
        limit: int = 1000,
        *,
        search: str | None = None,
        decision: str | None = None,
        source_type: str | None = None,
        category: str | None = None,
        min_score: float | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> str:
        events = self.get_events(
            page=1,
            page_size=limit,
            search=search,
            decision=decision,
            source_type=source_type,
            category=category,
            min_score=min_score,
            date_from=date_from,
            date_to=date_to,
        )["items"]
        buf = io.StringIO()
        fieldnames = [
            "timestamp", "date", "request_id", "endpoint", "source_type",
            "attack_category", "risk_score", "risk_level", "decision",
            "triggered_rules", "forwarded_to_upstream", "upstream_status",
            "latency_ms", "output_score", "canary_leaked", "false_positive",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for ev in events:
            row = {k: ev.get(k) for k in fieldnames}
            rules = ev.get("triggered_rules", [])
            row["triggered_rules"] = ";".join(
                r.get("rule_id", str(r)) if isinstance(r, dict) else str(r) for r in rules
            )
            writer.writerow(row)
        return buf.getvalue()
