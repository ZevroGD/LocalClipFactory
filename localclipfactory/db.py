"""SQLite state. Paths are stored relative to the app root so the folder can be moved."""
import sqlite3
import time
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS videos(
  id TEXT PRIMARY KEY,            -- YouTube id, or local-<hash> for local files
  source TEXT NOT NULL,           -- url or original file path
  title TEXT, channel TEXT, duration REAL,
  status TEXT NOT NULL DEFAULT 'new',   -- new | processing | ready | failed
  error TEXT,
  created REAL NOT NULL, updated REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS stages(
  video_id TEXT NOT NULL REFERENCES videos(id),
  stage TEXT NOT NULL,
  status TEXT NOT NULL,           -- running | done | failed
  started REAL, finished REAL, error TEXT,
  PRIMARY KEY(video_id, stage)
);
CREATE TABLE IF NOT EXISTS candidates(
  video_id TEXT NOT NULL REFERENCES videos(id),
  cand_id TEXT NOT NULL,
  rank INTEGER, status TEXT NOT NULL, final_score REAL,
  start REAL NOT NULL, end REAL NOT NULL, title TEXT, data TEXT NOT NULL,   -- data = full candidate JSON
  PRIMARY KEY(video_id, cand_id)
);
CREATE TABLE IF NOT EXISTS clips(
  video_id TEXT NOT NULL REFERENCES videos(id),
  cand_id TEXT NOT NULL,
  decision TEXT,                  -- ACCEPT | REJECT | NEEDS_REVIEW (QC); NULL until QC ran
  path TEXT, title TEXT, data TEXT,  -- path relative to app root; data = metadata + QC JSON
  updated REAL NOT NULL,
  PRIMARY KEY(video_id, cand_id)
);
CREATE TABLE IF NOT EXISTS feedback(
  video_id TEXT NOT NULL REFERENCES videos(id),
  cand_id TEXT NOT NULL,
  kind TEXT NOT NULL,             -- candidate | clip
  verdict TEXT NOT NULL,          -- good | bad | maybe   (for clips, good = approved)
  note TEXT, snapshot TEXT,       -- snapshot = JSON of the features at rating time (training data)
  created REAL NOT NULL,
  PRIMARY KEY(video_id, cand_id, kind)
);
CREATE TABLE IF NOT EXISTS artifacts(
  video_id TEXT NOT NULL REFERENCES videos(id),
  kind TEXT NOT NULL,             -- source | audio | proxy | metadata | transcript | candidates
  path TEXT NOT NULL,             -- relative to app root
  PRIMARY KEY(video_id, kind)
);
"""
SCHEMA_VERSION = "1"


class DB:
    def __init__(self, path, recover=True):
        self.conn = sqlite3.connect(str(path), timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.conn.execute("INSERT OR IGNORE INTO meta VALUES('schema_version', ?)", (SCHEMA_VERSION,))
        if recover:   # crash recovery: anything left 'running' by a dead process is retried (once, at program start)
            self.conn.execute("UPDATE stages SET status='failed', error='interrupted' WHERE status='running'")
            self.conn.execute("UPDATE videos SET status='failed', error='interrupted' WHERE status='processing'")
        self.conn.commit()

    @contextmanager
    def tx(self):
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def close(self): self.conn.close()

    # videos
    def upsert_video(self, vid, source, title=None, channel=None, duration=None):
        now = time.time()
        with self.tx() as c:
            c.execute("""INSERT INTO videos(id,source,title,channel,duration,created,updated)
                         VALUES(?,?,?,?,?,?,?)
                         ON CONFLICT(id) DO UPDATE SET
                           title=COALESCE(excluded.title,title), channel=COALESCE(excluded.channel,channel),
                           duration=COALESCE(excluded.duration,duration), updated=excluded.updated""",
                      (vid, source, title, channel, duration, now, now))

    def set_video_status(self, vid, status, error=None):
        with self.tx() as c:
            c.execute("UPDATE videos SET status=?, error=?, updated=? WHERE id=?",
                      (status, error, time.time(), vid))

    def get_video(self, vid): 
        return self.conn.execute("SELECT * FROM videos WHERE id=?", (vid,)).fetchone()

    def list_videos(self):
        return self.conn.execute("SELECT * FROM videos WHERE status != 'removed' ORDER BY created DESC").fetchall()

    # stages
    def get_stage(self, vid, stage):
        return self.conn.execute("SELECT * FROM stages WHERE video_id=? AND stage=?", (vid, stage)).fetchone()

    def stage_start(self, vid, stage):
        with self.tx() as c:
            c.execute("""INSERT INTO stages(video_id,stage,status,started) VALUES(?,?, 'running', ?)
                         ON CONFLICT(video_id,stage) DO UPDATE SET status='running', started=excluded.started,
                         finished=NULL, error=NULL""", (vid, stage, time.time()))

    def stage_finish(self, vid, stage, error=None):
        with self.tx() as c:
            c.execute("UPDATE stages SET status=?, finished=?, error=? WHERE video_id=? AND stage=?",
                      ("failed" if error else "done", time.time(), error, vid, stage))

    # artifacts
    def set_artifact(self, vid, kind, rel_path):
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO artifacts VALUES(?,?,?)", (vid, kind, rel_path))

    def artifacts(self, vid):
        return {r["kind"]: r["path"] for r in
                self.conn.execute("SELECT kind,path FROM artifacts WHERE video_id=?", (vid,))}

    # candidates
    def replace_candidates(self, vid, cands: list[dict]):
        import json
        with self.tx() as c:
            c.execute("DELETE FROM candidates WHERE video_id=?", (vid,))
            c.executemany("INSERT INTO candidates VALUES(?,?,?,?,?,?,?,?,?)",
                          [(vid, k["id"], k.get("rank"), k["status"], k["final_score"], k["start"], k["end"],
                            k["title"], json.dumps(k, ensure_ascii=False)) for k in cands])

    def list_candidates(self, vid):
        return self.conn.execute("SELECT * FROM candidates WHERE video_id=? ORDER BY COALESCE(rank,1e9), final_score DESC",
                                 (vid,)).fetchall()

    # clips
    def save_clip(self, vid, cid, decision, path, title, data: dict):
        import json
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO clips VALUES(?,?,?,?,?,?,?)",
                      (vid, cid, decision, path, title, json.dumps(data, ensure_ascii=False), time.time()))

    def list_clips(self, vid):
        return self.conn.execute("SELECT * FROM clips WHERE video_id=? ORDER BY updated", (vid,)).fetchall()

    # feedback (human labels, later used to improve clip selection)
    def set_feedback(self, vid, cid, kind, verdict, note, snapshot: dict):
        import json
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO feedback VALUES(?,?,?,?,?,?,?)",
                      (vid, cid, kind, verdict, note or "", json.dumps(snapshot, ensure_ascii=False), time.time()))

    def clear_feedback(self, vid, cid, kind):
        with self.tx() as c:
            c.execute("DELETE FROM feedback WHERE video_id=? AND cand_id=? AND kind=?", (vid, cid, kind))

    def list_feedback(self, vid):
        return self.conn.execute("SELECT video_id,cand_id,kind,verdict,note,created FROM feedback WHERE video_id=?",
                                 (vid,)).fetchall()

    def remove_video(self, vid):
        """Forget a video. The row and the user's ratings stay (they are training data) but the video is hidden."""
        with self.tx() as c:
            for table in ("artifacts", "stages", "candidates", "clips"):
                c.execute(f"DELETE FROM {table} WHERE video_id=?", (vid,))
            c.execute("UPDATE videos SET status='removed', error=NULL, updated=? WHERE id=?", (time.time(), vid))
