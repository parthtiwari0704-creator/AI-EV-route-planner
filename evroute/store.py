"""Accounts, organisations, API keys, saved trips, fleet vehicles and jobs (SQLite).

Designed for a single-server deployment (SQLite in WAL mode handles a small SaaS comfortably);
swap `connect()` for PostgreSQL when scaling out. GDPR: every personal record can be exported
(`export_user`) and erased (`delete_user`); passwords are stored as salted scrypt hashes, API
keys and session tokens only as SHA-256 hashes.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path

DB_PATH = os.getenv("EVROUTE_DB", str(Path(__file__).resolve().parent.parent / "artifacts" / "evroute.sqlite"))
SESSION_TTL_S = 14 * 86400

PLANS = {  # commercial tiers (prices are placeholders for the business plan, see docs/COMMERCIAL.md)
    "free": {"label": "Driver Free", "plans_per_day": 30, "fleet_vehicles": 0, "api": False, "live": True,
             "price_eur_month": 0},
    "pro": {"label": "Driver Pro", "plans_per_day": 500, "fleet_vehicles": 0, "api": False, "live": True,
            "price_eur_month": 4.99},
    "fleet": {"label": "Fleet", "plans_per_day": 20000, "fleet_vehicles": 250, "api": True, "live": True,
              "price_eur_month": 9.0, "per": "vehicle"},
    "enterprise": {"label": "Enterprise / API", "plans_per_day": 1_000_000, "fleet_vehicles": 100_000, "api": True,
                   "live": True, "price_eur_month": None},
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS orgs (id INTEGER PRIMARY KEY, name TEXT NOT NULL, plan TEXT NOT NULL DEFAULT 'free',
  created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, org_id INTEGER NOT NULL REFERENCES orgs(id) ON DELETE CASCADE,
  email TEXT UNIQUE NOT NULL, name TEXT, pw_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'owner',
  locale TEXT DEFAULT 'en', region TEXT DEFAULT 'eu', created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id)
  ON DELETE CASCADE, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS api_keys (id INTEGER PRIMARY KEY, org_id INTEGER NOT NULL REFERENCES orgs(id) ON DELETE CASCADE,
  user_id INTEGER REFERENCES users(id) ON DELETE SET NULL, name TEXT, prefix TEXT NOT NULL, key_hash TEXT UNIQUE NOT NULL,
  created REAL NOT NULL, last_used REAL, revoked INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS trips (id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
  org_id INTEGER REFERENCES orgs(id) ON DELETE CASCADE, created REAL NOT NULL, region TEXT, title TEXT,
  request TEXT NOT NULL, summary TEXT NOT NULL, coords TEXT);
CREATE TABLE IF NOT EXISTS vehicles (id INTEGER PRIMARY KEY, org_id INTEGER NOT NULL REFERENCES orgs(id) ON DELETE CASCADE,
  label TEXT NOT NULL, model TEXT NOT NULL, region TEXT NOT NULL, location TEXT NOT NULL, soc REAL NOT NULL,
  payload REAL, status TEXT NOT NULL DEFAULT 'idle', created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (id INTEGER PRIMARY KEY, org_id INTEGER NOT NULL REFERENCES orgs(id) ON DELETE CASCADE,
  ref TEXT, origin TEXT NOT NULL, dest TEXT NOT NULL, region TEXT NOT NULL, ready_hour REAL NOT NULL,
  deadline_h REAL, payload REAL, status TEXT NOT NULL DEFAULT 'open', vehicle_id INTEGER REFERENCES vehicles(id)
  ON DELETE SET NULL, plan TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS usage (org_id INTEGER NOT NULL, day TEXT NOT NULL, n INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (org_id, day));
"""

_local = threading.local()


def connect(path: str | None = None) -> sqlite3.Connection:
    path = path or DB_PATH
    con = getattr(_local, "con", None)
    if con is None or getattr(_local, "path", None) != path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path, check_same_thread=False)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
        con.executescript(SCHEMA)
        _local.con, _local.path = con, path
    return con


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


# ---------------------------------------------------------------- passwords
def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${h.hex()}"


def verify_password(pw: str, stored: str) -> bool:
    try:
        _, salt, h = stored.split("$")
        h2 = hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1, dklen=32)
        return hmac.compare_digest(h2.hex(), h)
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------- users / sessions
class AuthError(Exception):
    pass


def create_user(email: str, password: str, name: str = "", org_name: str | None = None, plan: str = "free",
                region: str = "eu", locale: str = "en") -> dict:
    email = email.strip().lower()
    if "@" not in email or len(email) > 254:
        raise AuthError("invalid email")
    if len(password) < 8:
        raise AuthError("password must have at least 8 characters")
    if plan not in PLANS:
        raise AuthError("unknown plan")
    con = connect()
    if con.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
        raise AuthError("email already registered")
    now = time.time()
    with con:
        cur = con.execute("INSERT INTO orgs(name, plan, created) VALUES (?,?,?)", (org_name or name or email, plan, now))
        org = cur.lastrowid
        cur = con.execute("INSERT INTO users(org_id,email,name,pw_hash,role,locale,region,created) VALUES (?,?,?,?,?,?,?,?)",
                          (org, email, name, hash_password(password), "owner", locale, region, now))
    return get_user(cur.lastrowid)


def get_user(uid: int) -> dict | None:
    r = connect().execute("SELECT u.id,u.email,u.name,u.role,u.locale,u.region,u.created,u.org_id,o.name AS org_name,"
                          "o.plan FROM users u JOIN orgs o ON o.id=u.org_id WHERE u.id=?", (uid,)).fetchone()
    return dict(r) if r else None


def login(email: str, password: str) -> tuple[str, dict]:
    con = connect()
    r = con.execute("SELECT id, pw_hash FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
    if not r or not verify_password(password, r["pw_hash"]):
        raise AuthError("wrong email or password")
    token = "evs_" + secrets.token_urlsafe(32)
    with con:
        con.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
        con.execute("INSERT INTO sessions VALUES (?,?,?)", (_sha(token), r["id"], time.time() + SESSION_TTL_S))
    return token, get_user(r["id"])


def logout(token: str) -> None:
    with connect() as con:
        con.execute("DELETE FROM sessions WHERE token_hash=?", (_sha(token),))


def user_from_token(token: str) -> dict | None:
    r = connect().execute("SELECT user_id FROM sessions WHERE token_hash=? AND expires>?", (_sha(token), time.time())).fetchone()
    return get_user(r["user_id"]) if r else None


def set_plan(org_id: int, plan: str) -> None:
    if plan not in PLANS:
        raise AuthError("unknown plan")
    with connect() as con:
        con.execute("UPDATE orgs SET plan=? WHERE id=?", (plan, org_id))


# ---------------------------------------------------------------- API keys
def create_api_key(org_id: int, user_id: int | None, name: str = "default") -> dict:
    raw = "evr_live_" + secrets.token_urlsafe(30)
    with connect() as con:
        cur = con.execute("INSERT INTO api_keys(org_id,user_id,name,prefix,key_hash,created) VALUES (?,?,?,?,?,?)",
                          (org_id, user_id, name, raw[:13], _sha(raw), time.time()))
    return {"id": cur.lastrowid, "name": name, "key": raw, "prefix": raw[:13],
            "note": "Store this key now — it is shown only once."}


def list_api_keys(org_id: int) -> list[dict]:
    rows = connect().execute("SELECT id,name,prefix,created,last_used,revoked FROM api_keys WHERE org_id=? ORDER BY id",
                             (org_id,)).fetchall()
    return [dict(r) for r in rows]


def revoke_api_key(org_id: int, key_id: int) -> bool:
    with connect() as con:
        return con.execute("UPDATE api_keys SET revoked=1 WHERE id=? AND org_id=?", (key_id, org_id)).rowcount > 0


def org_from_api_key(raw: str) -> dict | None:
    con = connect()
    r = con.execute("SELECT k.id, k.org_id, k.user_id, o.plan, o.name FROM api_keys k JOIN orgs o ON o.id=k.org_id "
                    "WHERE k.key_hash=? AND k.revoked=0", (_sha(raw),)).fetchone()
    if not r:
        return None
    with con:
        con.execute("UPDATE api_keys SET last_used=? WHERE id=?", (time.time(), r["id"]))
    return {"org_id": r["org_id"], "user_id": r["user_id"], "plan": r["plan"], "org_name": r["name"], "via": "api_key"}


# ---------------------------------------------------------------- quotas
def consume_quota(org_id: int, plan: str, n: int = 1) -> tuple[bool, int]:
    day = time.strftime("%Y-%m-%d", time.gmtime())
    con = connect()
    with con:
        con.execute("INSERT INTO usage(org_id,day,n) VALUES (?,?,0) ON CONFLICT(org_id,day) DO NOTHING", (org_id, day))
        used = con.execute("SELECT n FROM usage WHERE org_id=? AND day=?", (org_id, day)).fetchone()["n"]
        limit = PLANS[plan]["plans_per_day"]
        if used + n > limit:
            return False, limit - used
        con.execute("UPDATE usage SET n=n+? WHERE org_id=? AND day=?", (n, org_id, day))
    return True, limit - used - n


# ---------------------------------------------------------------- trips
def save_trip(user_id: int | None, org_id: int, region: str, title: str, request: dict, summary: dict, coords) -> int:
    with connect() as con:
        cur = con.execute("INSERT INTO trips(user_id,org_id,created,region,title,request,summary,coords) VALUES (?,?,?,?,?,?,?,?)",
                          (user_id, org_id, time.time(), region, title, json.dumps(request), json.dumps(summary),
                           json.dumps(coords)))
    return cur.lastrowid


def list_trips(org_id: int, user_id: int | None = None, limit: int = 100) -> list[dict]:
    q = "SELECT id,created,region,title,request,summary FROM trips WHERE org_id=?"
    args: list = [org_id]
    if user_id is not None:
        q += " AND user_id=?"
        args.append(user_id)
    rows = connect().execute(q + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
    return [{**dict(r), "request": json.loads(r["request"]), "summary": json.loads(r["summary"])} for r in rows]


def get_trip(org_id: int, trip_id: int) -> dict | None:
    r = connect().execute("SELECT * FROM trips WHERE id=? AND org_id=?", (trip_id, org_id)).fetchone()
    if not r:
        return None
    d = dict(r)
    for k in ("request", "summary", "coords"):
        d[k] = json.loads(d[k]) if d[k] else None
    return d


def delete_trip(org_id: int, trip_id: int) -> bool:
    with connect() as con:
        return con.execute("DELETE FROM trips WHERE id=? AND org_id=?", (trip_id, org_id)).rowcount > 0


# ---------------------------------------------------------------- fleet
def add_vehicle(org_id: int, label: str, model: str, region: str, location: str, soc: float, payload: float | None) -> int:
    with connect() as con:
        return con.execute("INSERT INTO vehicles(org_id,label,model,region,location,soc,payload,created) VALUES (?,?,?,?,?,?,?,?)",
                           (org_id, label, model, region, location, soc, payload, time.time())).lastrowid


def list_vehicles(org_id: int) -> list[dict]:
    return [dict(r) for r in connect().execute("SELECT * FROM vehicles WHERE org_id=? ORDER BY id", (org_id,)).fetchall()]


def update_vehicle(org_id: int, vid: int, **kw) -> bool:
    allowed = {k: v for k, v in kw.items() if k in ("label", "location", "soc", "payload", "status") and v is not None}
    if not allowed:
        return False
    sets = ",".join(f"{k}=?" for k in allowed)
    with connect() as con:
        return con.execute(f"UPDATE vehicles SET {sets} WHERE id=? AND org_id=?", (*allowed.values(), vid, org_id)).rowcount > 0


def delete_vehicle(org_id: int, vid: int) -> bool:
    with connect() as con:
        return con.execute("DELETE FROM vehicles WHERE id=? AND org_id=?", (vid, org_id)).rowcount > 0


def add_job(org_id: int, ref: str, origin: str, dest: str, region: str, ready_hour: float, deadline_h: float | None,
            payload: float | None) -> int:
    with connect() as con:
        return con.execute("INSERT INTO jobs(org_id,ref,origin,dest,region,ready_hour,deadline_h,payload,created) "
                           "VALUES (?,?,?,?,?,?,?,?,?)",
                           (org_id, ref, origin, dest, region, ready_hour, deadline_h, payload, time.time())).lastrowid


def list_jobs(org_id: int, status: str | None = None) -> list[dict]:
    q, a = "SELECT * FROM jobs WHERE org_id=?", [org_id]
    if status:
        q += " AND status=?"
        a.append(status)
    rows = connect().execute(q + " ORDER BY id", a).fetchall()
    return [{**dict(r), "plan": json.loads(r["plan"]) if r["plan"] else None} for r in rows]


def assign_job(org_id: int, job_id: int, vehicle_id: int | None, plan: dict | None, status: str) -> None:
    with connect() as con:
        con.execute("UPDATE jobs SET vehicle_id=?, plan=?, status=? WHERE id=? AND org_id=?",
                    (vehicle_id, json.dumps(plan) if plan else None, status, job_id, org_id))


def delete_job(org_id: int, job_id: int) -> bool:
    with connect() as con:
        return con.execute("DELETE FROM jobs WHERE id=? AND org_id=?", (job_id, org_id)).rowcount > 0


# ---------------------------------------------------------------- GDPR
def export_user(uid: int) -> dict:
    u = get_user(uid)
    if not u:
        return {}
    org = u["org_id"]
    return {"user": u, "trips": list_trips(org, uid, limit=10_000), "api_keys": list_api_keys(org),
            "fleet_vehicles": list_vehicles(org) if u["role"] == "owner" else [],
            "jobs": list_jobs(org) if u["role"] == "owner" else [], "exported_at": time.time()}


def delete_user(uid: int) -> None:
    """Erase the user; if they own the organisation and are its only member, erase the organisation too."""
    u = get_user(uid)
    if not u:
        return
    con = connect()
    with con:
        n = con.execute("SELECT COUNT(*) AS n FROM users WHERE org_id=?", (u["org_id"],)).fetchone()["n"]
        con.execute("DELETE FROM users WHERE id=?", (uid,))
        if n == 1:
            con.execute("DELETE FROM orgs WHERE id=?", (u["org_id"],))
            con.execute("DELETE FROM usage WHERE org_id=?", (u["org_id"],))
