"""Host-bound SQLite ledger and singleton lock, tested on CPU only.

No background worker is started by this module. Terminal failures never requeue
automatically; an interrupted attempt retains its events and compute charges.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
import time


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def host_identity():
    machine = Path("/etc/machine-id").read_text().strip()
    return hashlib.sha256((socket.gethostname() + ":" + machine).encode()).hexdigest()


def local_filesystem(path):
    resolved = Path(path).resolve()
    mounts = []
    for line in Path("/proc/mounts").read_text().splitlines():
        fields = line.split()
        if len(fields) < 3:
            continue
        mount = Path(fields[1].replace("\\040", " "))
        if resolved == mount or mount in resolved.parents:
            mounts.append((len(str(mount)), fields[2]))
    filesystem = max(mounts)[1] if mounts else None
    if filesystem not in {"ext4", "ext3", "ext2", "xfs", "btrfs", "tmpfs", "overlay", "zfs"}:
        raise RuntimeError("SQLite requires a verified host-local filesystem: " + str(filesystem))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with temporary.open("x") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def supervisor_lock(path):
    with Path(path).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class DurableQueue:
    def __init__(self, path, *, campaign_token_limit, node_identity=None):
        if type(campaign_token_limit) is not int or campaign_token_limit <= 0:
            raise ValueError("positive integer campaign ceiling required")
        local_filesystem(Path(path).parent)
        self.db = sqlite3.connect(path, timeout=5, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        identity = node_identity or host_identity()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS tasks(
              task_id TEXT PRIMARY KEY, specification TEXT NOT NULL,
              status TEXT NOT NULL, result TEXT, created REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS events(
              seq INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,
              created REAL NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL);
        """)
        try:
            with self.transaction():
                for key, value in (("node_identity", identity),
                                   ("campaign_token_limit", str(campaign_token_limit)),
                                   ("charged_tokens", "0")):
                    row = self.db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
                    if row and key != "charged_tokens" and row[0] != value:
                        raise RuntimeError("host/budget mismatch; never share or reset this SQLite ledger")
                    self.db.execute("INSERT OR IGNORE INTO metadata VALUES (?,?)", (key, value))
        except BaseException:
            self.db.close()
            raise
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            if self.db.in_transaction:
                self.db.execute("ROLLBACK")
            raise

    def close(self):
        self.db.close()

    def enqueue(self, specification):
        required = {"method", "dataset", "question_id", "seed", "config_sha256", "source_sha256"}
        if not required.issubset(specification):
            raise ValueError("task must identify method, question, seed, config and source")
        raw = canonical(specification)
        task_id = hashlib.sha256(raw.encode()).hexdigest()
        with self.transaction():
            self.db.execute("INSERT OR IGNORE INTO tasks VALUES (?,?, 'PENDING', NULL,?)",
                            (task_id, raw, time.time()))
        return task_id

    def claim(self):
        with self.transaction():
            row = self.db.execute("SELECT * FROM tasks WHERE status='PENDING' ORDER BY created,task_id LIMIT 1").fetchone()
            if row is None:
                return None
            self.db.execute("UPDATE tasks SET status='RUNNING' WHERE task_id=?", (row["task_id"],))
            self._event(row["task_id"], "CLAIM", {})
            return dict(row)

    def _event(self, task_id, kind, payload):
        self.db.execute("INSERT INTO events(task_id,created,kind,payload) VALUES (?,?,?,?)",
                        (task_id, time.time(), kind, canonical(payload)))

    def record(self, task_id, kind, payload, *, generated_tokens=0):
        """Durable per-token/chunk charge. Caller checks remaining BEFORE forward."""
        if type(generated_tokens) is not int or generated_tokens < 0:
            raise ValueError("nonnegative integer charge required")
        with self.transaction():
            row = self.db.execute("SELECT status FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None or row[0] != "RUNNING":
                raise ValueError("only a running task accepts events")
            metadata = dict(self.db.execute("SELECT key,value FROM metadata"))
            total = int(metadata["charged_tokens"]) + generated_tokens
            if total > int(metadata["campaign_token_limit"]):
                raise RuntimeError("campaign compute ceiling would be exceeded")
            self.db.execute("UPDATE metadata SET value=? WHERE key='charged_tokens'", (str(total),))
            self._event(task_id, kind, {"generated_tokens": generated_tokens, "payload": payload})

    def finish(self, task_id, status, result):
        if status not in {"SUCCEEDED", "FAILED", "INTERRUPTED", "TRUNCATED"}:
            raise ValueError("explicit terminal status required")
        with self.transaction():
            count = self.db.execute("UPDATE tasks SET status=?,result=? WHERE task_id=? AND status='RUNNING'",
                                    (status, canonical(result), task_id)).rowcount
            if count != 1:
                raise ValueError("terminal task cannot be overwritten or implicitly retried")
            self._event(task_id, status, result)

    def task(self, task_id):
        row = self.db.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        return dict(row) if row else None
