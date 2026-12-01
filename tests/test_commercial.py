from fastapi.testclient import TestClient

from evroute.api import app
from evroute import store

c = TestClient(app)


def _signup(email, plan="free"):
    r = c.post("/api/auth/signup", json={"email": email, "password": "correct-horse-9", "name": "T", "plan": plan,
                                          "accept_terms": True})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


def test_accounts_trips_gdpr():
    assert c.post("/api/auth/signup", json={"email": "a@b.eu", "password": "short", "accept_terms": True}).status_code == 422
    h = _signup("driver@example.eu")
    assert c.post("/api/auth/login", json={"email": "driver@example.eu", "password": "wrong-pass"}).status_code == 401
    r = c.post("/api/plan", headers=h, json={"region": "eu", "origin": "Paris", "dest": "Lyon", "vehicle": "idthree",
                                            "temp": -2, "simulate": 20})
    assert r.status_code == 200 and r.json()["currency"] == "EUR" and r.json()["risk_aware"]["feasible"]
    tid = r.json()["trip_id"]
    assert c.get("/api/trips", headers=h).json()[0]["id"] == tid
    assert "<trkpt" in c.get(f"/api/trips/{tid}/gpx", headers=h).text
    assert c.post("/api/keys", headers=h, json={}).status_code == 403          # free plan: no API keys
    exp = c.get("/api/me/export", headers=h).json()
    assert exp["user"]["email"] == "driver@example.eu" and len(exp["trips"]) == 1
    assert c.delete("/api/me", headers=h).json()["deleted"]
    assert c.get("/api/me", headers=h).status_code == 401
    assert store.connect().execute("SELECT COUNT(*) FROM trips WHERE id=?", (tid,)).fetchone()[0] == 0


def test_fleet_api_key_and_dispatch():
    h = _signup("ops@logistics.eu", plan="fleet")
    k = c.post("/api/keys", headers=h, json={"name": "erp"}).json()["key"]
    kh = {"X-API-Key": k}
    assert c.get("/api/fleet/vehicles", headers={"X-API-Key": "evr_live_nope"}).status_code == 401
    assert c.post("/api/fleet/demo", headers=kh).json()["ok"]
    assert len(c.get("/api/fleet/vehicles", headers=kh).json()) == 5
    r = c.post("/api/fleet/dispatch", headers=kh, json={"region": "eu", "alpha": 0.1, "temp": 5, "commit": True})
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["assignments"]) >= 3
    vids = [a["vehicle_id"] for a in d["assignments"]]
    assert len(vids) == len(set(vids))                                        # one job per vehicle
    s = c.get("/api/fleet/summary", headers=kh).json()
    assert s["jobs_assigned"] == len(d["assignments"])
    other = _signup("someone@else.eu", plan="fleet")
    assert c.get("/api/fleet/vehicles", headers=other).json() == []           # tenant isolation


def test_quota_and_pricing():
    assert set(c.get("/api/pricing").json()) >= {"free", "pro", "fleet", "enterprise"}
    h = _signup("quota@example.eu")
    org = c.get("/api/me", headers=h).json()["user"]["org_id"]
    ok, left = store.consume_quota(org, "free", 30)
    assert ok and left == 0
    r = c.post("/api/plan", headers=h, json={"origin": "Delhi", "dest": "Agra", "simulate": 0})
    assert r.status_code == 429
