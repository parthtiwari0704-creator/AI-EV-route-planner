from fastapi.testclient import TestClient


def test_api_plan_and_meta():
    from evroute.api import app

    c = TestClient(app)
    m = c.get("/api/meta").json()
    assert len(m["cities"]) == 43 and m["vehicles"]
    r = c.post("/api/plan", json={"origin": "Delhi", "dest": "Jaipur", "simulate": 30}).json()
    assert r["risk_aware"]["feasible"] and "sim" in r["risk_aware"]
    assert c.post("/api/plan", json={"origin": "Delhi", "dest": "Atlantis"}).status_code == 400
    assert c.get("/").status_code == 200
