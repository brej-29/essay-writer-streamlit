"""Local SQLite persistence. Everything stays on this machine (default: ~/.verity/verity.db).

Online, one process serves every visitor, so each browser session gets its own throwaway folder instead."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, created REAL, title TEXT, topic TEXT, mode TEXT, trust REAL, grade TEXT,
  words INTEGER, sources INTEGER, config TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS coach_sessions (
  id TEXT PRIMARY KEY, created REAL, profile TEXT, mode TEXT, goal TEXT, overall REAL, metrics TEXT, feedback TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS profiles (
  name TEXT PRIMARY KEY, created REAL, updated REAL, voice TEXT, metrics TEXT, samples INTEGER);
CREATE TABLE IF NOT EXISTS llm_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, run_id TEXT, purpose TEXT, provider TEXT, model TEXT,
  latency REAL, in_tok INTEGER, out_tok INTEGER, ok INTEGER, error TEXT);
CREATE TABLE IF NOT EXISTS ref_checks (
  id TEXT PRIMARY KEY, created REAL, n INTEGER, verified INTEGER, flagged INTEGER, result TEXT);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
"""


def hosted() -> bool:
    """True on Streamlit Community Cloud (which runs apps from /mount/src), or when VERITY_HOSTED is set."""
    return bool(os.environ.get("VERITY_HOSTED")) or Path(__file__).resolve().as_posix().startswith("/mount/src")


def home() -> Path:
    if hosted():
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx()
        p = Path(tempfile.gettempdir()) / "verity-hosted" / (ctx.session_id if ctx else "none")
    else:
        p = Path(os.environ.get("VERITY_HOME", Path.home() / ".verity"))
    p.mkdir(parents=True, exist_ok=True)
    return p


class Store:
    def __init__(self, path: Optional[str] = None):
        self.path = str(path or home() / "verity.db")
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    # -------------------------------------------------------------- settings
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._conn() as c:
            r = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(r["value"]) if r else default

    def set_setting(self, key: str, value: Any) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)", (key, json.dumps(value)))

    # -------------------------------------------------------------- runs
    def save_run(self, result: Dict[str, Any], run_id: Optional[str] = None) -> str:
        rid = run_id or result.get("run_id") or uuid.uuid4().hex[:12]
        rep = result.get("verification") or {}
        cfg = result.get("config") or {}
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO runs VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                rid, result.get("created", time.time()), result.get("title", "Untitled"), cfg.get("topic", ""),
                cfg.get("mode", ""), rep.get("score"), rep.get("grade"), result.get("words", 0),
                len(result.get("sources", [])), json.dumps(cfg), json.dumps(result)))
        return rid

    def list_runs(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT id,created,title,topic,mode,trust,grade,words,sources FROM runs "
                             "ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def load_run(self, rid: str) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            r = c.execute("SELECT result FROM runs WHERE id=?", (rid,)).fetchone()
        return json.loads(r["result"]) if r else None

    def delete_run(self, rid: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM runs WHERE id=?", (rid,))

    # -------------------------------------------------------------- coach
    def save_coach(self, profile: str, mode: str, goal: str, overall: float, metrics: Dict, feedback: Dict, text: str) -> str:
        sid = uuid.uuid4().hex[:12]
        with self._conn() as c:
            c.execute("INSERT INTO coach_sessions VALUES(?,?,?,?,?,?,?,?,?)", (
                sid, time.time(), profile, mode, goal, overall, json.dumps(metrics), json.dumps(feedback), text))
        return sid

    def list_coach(self, profile: Optional[str] = None, limit: int = 200) -> List[Dict[str, Any]]:
        q = "SELECT * FROM coach_sessions"
        args: tuple = ()
        if profile:
            q += " WHERE profile=?"
            args = (profile,)
        q += " ORDER BY created ASC LIMIT ?"
        with self._conn() as c:
            rows = c.execute(q, args + (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metrics"] = json.loads(d["metrics"] or "{}")
            d["feedback"] = json.loads(d["feedback"] or "{}")
            out.append(d)
        return out

    def delete_coach(self, sid: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM coach_sessions WHERE id=?", (sid,))

    # -------------------------------------------------------------- voice profiles
    def save_profile(self, name: str, voice: Dict, metrics: Dict, samples: int) -> None:
        now = time.time()
        with self._conn() as c:
            c.execute("INSERT INTO profiles VALUES(?,?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET "
                      "updated=excluded.updated, voice=excluded.voice, metrics=excluded.metrics, samples=excluded.samples",
                      (name, now, now, json.dumps(voice), json.dumps(metrics), samples))

    def list_profiles(self) -> List[Dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM profiles ORDER BY updated DESC").fetchall()
        return [{**dict(r), "voice": json.loads(r["voice"] or "{}"), "metrics": json.loads(r["metrics"] or "{}")} for r in rows]

    def delete_profile(self, name: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM profiles WHERE name=?", (name,))

    # -------------------------------------------------------------- telemetry
    def log_call(self, run_id: str, rec: Any) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO llm_calls(ts,run_id,purpose,provider,model,latency,in_tok,out_tok,ok,error) "
                      "VALUES(?,?,?,?,?,?,?,?,?,?)", (time.time(), run_id, rec.purpose, rec.provider, rec.model,
                                                      rec.latency_s, rec.input_tokens, rec.output_tokens,
                                                      int(rec.ok), rec.error))

    def call_stats(self) -> Dict[str, Any]:
        with self._conn() as c:
            r = c.execute("SELECT COUNT(*) n, COALESCE(SUM(in_tok),0) i, COALESCE(SUM(out_tok),0) o, "
                          "COALESCE(AVG(latency),0) l FROM llm_calls").fetchone()
        return dict(r)

    def save_ref_check(self, results: List[Dict[str, Any]]) -> str:
        rid = uuid.uuid4().hex[:12]
        ver = sum(1 for r in results if r["status"] == "verified")
        with self._conn() as c:
            c.execute("INSERT INTO ref_checks VALUES(?,?,?,?,?,?)",
                      (rid, time.time(), len(results), ver, len(results) - ver, json.dumps(results)))
        return rid

    def totals(self) -> Dict[str, Any]:
        with self._conn() as c:
            runs = c.execute("SELECT COUNT(*) n, AVG(trust) t, COALESCE(SUM(words),0) w FROM runs").fetchone()
            coach = c.execute("SELECT COUNT(*) n FROM coach_sessions").fetchone()
            refs = c.execute("SELECT COALESCE(SUM(n),0) n, COALESCE(SUM(flagged),0) f FROM ref_checks").fetchone()
            claims = 0
            caught = 0
            for (res,) in c.execute("SELECT result FROM runs").fetchall():
                try:
                    d = json.loads(res)
                    for h in d.get("verification_history", []):
                        cnt = h.get("counts", {})
                        caught += sum(cnt.get(k, 0) for k in ("fabricated_citation", "unsupported", "contradicted", "partial", "needs_citation"))
                    cnt = (d.get("verification") or {}).get("counts", {})
                    claims += sum(v for k, v in cnt.items() if k != "opinion")
                except Exception:
                    pass
        return {"runs": runs["n"], "avg_trust": runs["t"], "words": runs["w"], "coach": coach["n"],
                "refs_checked": refs["n"], "refs_flagged": refs["f"], "claims_checked": claims, "issues_caught": caught}
