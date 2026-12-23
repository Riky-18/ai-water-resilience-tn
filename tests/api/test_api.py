"""API contract tests for Section 9.1 endpoints."""

from __future__ import annotations

from tests.conftest import login_token


def test_health_is_public(test_ctx):
    client, _ = test_ctx
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
    assert "x-request-id" in r.headers


def test_districts_and_validation_errors(test_ctx):
    client, pw = test_ctx
    tok = login_token(client, "general@example.com", pw)["access_token"]
    headers = {"Authorization": f"Bearer {tok}"}

    r = client.get("/api/v1/districts", headers=headers)
    assert r.status_code == 200
    assert len(r.json()) == 38

    # Bad district format -> 422
    r_bad = client.post(
        "/api/v1/predict/rainfall",
        json={"district_id": "INVALID", "target_month": "2024-10"},
        headers=headers,
    )
    assert r_bad.status_code == 422

    # Non-existent district ID with valid format -> 404
    r_404 = client.post(
        "/api/v1/predict/rainfall",
        json={"district_id": "TN-99", "target_month": "2024-10"},
        headers=headers,
    )
    assert r_404.status_code == 404


def test_predict_endpoints_and_honest_labels(test_ctx):
    client, pw = test_ctx
    auth_tok = login_token(client, "authority@example.com", pw)["access_token"]
    headers = {"Authorization": f"Bearer {auth_tok}"}

    # Freshness metadata reflects extended 2026 data
    r_fresh = client.get("/api/v1/meta/freshness", headers=headers)
    assert r_fresh.status_code == 200, r_fresh.text
    fresh = r_fresh.json()
    latest_obs = fresh["latest_complete_month"]
    rain_target = fresh["latest_rain_forecast_month"]

    # Rainfall (forecast next month from latest complete month)
    r_rain = client.post(
        "/api/v1/predict/rainfall",
        json={"district_id": "TN-03", "target_month": rain_target},
        headers=headers,
    )
    assert r_rain.status_code == 200, r_rain.text
    rain = r_rain.json()
    assert rain["unit"] == "mm/month"
    assert rain["model_version"] == "v1.0-mvp"
    assert rain["data_date"] == latest_obs
    assert rain["target_date"] == rain_target
    assert rain["value"] >= 0.0
    assert rain["details"]["is_future_forecast"] is True
    assert "no observed value yet" in rain["limitation_note"].lower()

    # Drought (must be marked experimental)
    r_drought = client.post(
        "/api/v1/predict/drought",
        json={"district_id": "TN-03", "as_of": "2024-09"},
        headers=headers,
    )
    assert r_drought.status_code == 200, r_drought.text
    dr = r_drought.json()
    assert dr["status"] == "experimental"
    assert "experimental" in dr["label"].lower()
    assert dr["value"] in ("Low", "Medium", "High")

    # Availability (must report stale reservoir end date 2025-05-08)
    r_avail = client.post(
        "/api/v1/predict/availability",
        json={"system_id": "Mettur", "horizon_days": 7},
        headers=headers,
    )
    assert r_avail.status_code == 200, r_avail.text
    av = r_avail.json()
    assert av["unit"] == "MCM"
    assert av["data_date"] == "2025-05-08"
    assert av["is_stale"] is True
    assert "stale" in av["limitation_note"].lower()

    # Demand (must be marked Istanbul proxy and return 7 days)
    r_dem = client.post(
        "/api/v1/predict/demand",
        json={"zone_id": "istanbul_proxy"},
        headers=headers,
    )
    assert r_dem.status_code == 200, r_dem.text
    dm = r_dem.json()
    assert "istanbul proxy" in dm["label"].lower()
    assert len(dm["value"]) == 7
    assert dm["unit"] == "m3/day"

    # Recommendations
    r_rec = client.get(
        "/api/v1/recommendations?district_id=TN-03&system_id=Mettur&agricultural=true",
        headers=headers,
    )
    assert r_rec.status_code == 200, r_rec.text
    rec = r_rec.json()
    assert rec["label"] == "Rule-based advice"
    assert any(c["rule_id"] == "R7" for c in rec["recommendations"])


def test_history_endpoints_and_rbac(test_ctx):
    client, pw = test_ctx
    gen_tok = login_token(client, "general@example.com", pw)["access_token"]
    auth_tok = login_token(client, "authority@example.com", pw)["access_token"]
    gen_h = {"Authorization": f"Bearer {gen_tok}"}
    auth_h = {"Authorization": f"Bearer {auth_tok}"}

    # Climate history (General+)
    r_clim = client.get("/api/v1/history/climate?district_id=TN-03&start_year=2020&end_year=2025", headers=gen_h)
    assert r_clim.status_code == 200
    assert len(r_clim.json()["rows"]) == 72

    # Invalid year range -> 422
    r_bad_yr = client.get("/api/v1/history/climate?district_id=TN-03&start_year=2025&end_year=2020", headers=gen_h)
    assert r_bad_yr.status_code == 422

    # Reservoir & demand history require Water Authority+
    assert client.get("/api/v1/history/reservoir?system_id=Mettur", headers=gen_h).status_code == 403
    assert client.get("/api/v1/history/demand", headers=gen_h).status_code == 403

    r_res = client.get("/api/v1/history/reservoir?system_id=Mettur&weeks=52", headers=auth_h)
    assert r_res.status_code == 200
    assert r_res.json()["data_end_date"] == "2025-05-08"
    assert r_res.json()["is_stale"] is True
    assert len(r_res.json()["rows"]) == 52

    r_dem = client.get("/api/v1/history/demand?days=30", headers=auth_h)
    assert r_dem.status_code == 200
    assert r_dem.json()["label"] == "Istanbul proxy"
    assert len(r_dem.json()["rows"]) == 30
