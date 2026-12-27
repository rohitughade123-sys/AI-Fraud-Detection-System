"""Automated test suite for AI Fraud Detection System (PaySim v2.0)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest

import app as app_module
from fraud_pipeline import (
    DEFAULT_DATA_PATH,
    RAW_REQUIRED_COLUMNS,
    FraudModelService,
    ValidationError,
    engineer_features,
    sanitize_csv_cell,
    validate_transaction_dict,
)

BASE_DIR = Path(__file__).resolve().parent.parent

VALID_TX = {
    "step": 120,
    "type": "PAYMENT",
    "amount": 1850.0,
    "oldbalanceOrg": 24500.0,
    "newbalanceOrig": 22650.0,
    "oldbalanceDest": 0.0,
    "newbalanceDest": 0.0,
}

FRAUD_LIKE_TX = {
    "step": 398,
    "type": "CASH_OUT",
    "amount": 420000.0,
    "oldbalanceOrg": 420000.0,
    "newbalanceOrig": 0.0,
    "oldbalanceDest": 15000.0,
    "newbalanceDest": 435000.0,
}


@pytest.fixture()
def client():
    test_app = app_module.create_app()
    test_app.config["TESTING"] = True
    with test_app.test_client() as c:
        yield c


def test_paysim_sample_exists_and_matches_constraints():
    assert DEFAULT_DATA_PATH.exists(), "data/paysim_5k.csv should exist"
    df = pd.read_csv(DEFAULT_DATA_PATH)
    assert len(df) == 5000
    assert set(RAW_REQUIRED_COLUMNS + ["isFraud"]).issubset(df.columns)
    assert set(df["isFraud"].unique()) == {0, 1}
    assert df["isFraud"].sum() == 250

    meta_path = BASE_DIR / "data" / "sampling_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["random_seed"] == 42
    assert meta["sampled_dataset"]["total_rows"] == 5000
    assert meta["sampled_dataset"]["fraud_rows"] == 250


def test_feature_engineering_deterministic():
    df = pd.DataFrame([VALID_TX])
    f1 = engineer_features(df)
    f2 = engineer_features(df)
    pd.testing.assert_frame_equal(f1, f2)
    assert f1.loc[0, "hour_of_day"] == 120 % 24
    assert f1.loc[0, "orig_balance_diff"] == pytest.approx(1850.0)


@pytest.mark.parametrize(
    "bad_patch",
    [
        {"type": "CRYPTO"},
        {"amount": -50},
        {"amount": "NaN"},
        {"amount": "inf"},
        {"step": 0},
        {"step": 12.5},
        {"oldbalanceOrg": ""},
    ],
)
def test_validation_rejects_invalid_inputs(bad_patch):
    payload = dict(VALID_TX)
    payload.update(bad_patch)
    with pytest.raises(ValidationError):
        validate_transaction_dict(payload)


def test_model_bundle_loads_and_explains():
    service = FraudModelService.load()
    res = service.predict_one(FRAUD_LIKE_TX, include_explanation=True)
    assert 0.0 <= res["fraud_probability"] <= 1.0
    assert res["risk_level"] in ("Low Risk", "Medium Risk", "High Risk")
    assert res["explanation"]["method"].startswith("SHAP")
    assert len(res["explanation"]["contributions"]) > 0
    for c in res["explanation"]["contributions"]:
        assert c["direction"] in ("increases_risk", "decreases_risk")


def test_api_health_and_model_info(client):
    r1 = client.get("/api/health")
    assert r1.status_code == 200
    assert r1.get_json()["status"] == "ok"
    assert r1.headers.get("X-Content-Type-Options") == "nosniff"
    assert r1.headers.get("X-Frame-Options") == "DENY"

    r2 = client.get("/api/model-info")
    assert r2.status_code == 200
    body = r2.get_json()
    assert "model_name" in body
    assert body["valid_types"] == ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def test_api_predict_valid_and_invalid(client):
    ok = client.post("/api/predict", json=VALID_TX)
    assert ok.status_code == 200
    data = ok.get_json()
    assert data["prediction_label"] in ("LEGITIMATE", "SUSPICIOUS", "FRAUD")
    assert "transaction_id" in data

    bad = client.post("/api/predict", json={"type": "PAYMENT", "amount": -1})
    assert bad.status_code == 400
    assert "error" in bad.get_json()

    not_json = client.post("/api/predict", data="not json", content_type="text/plain")
    assert not_json.status_code == 400


def test_web_pages_and_report_security(client):
    for route in ("/", "/predict", "/batch", "/models", "/history"):
        res = client.get(route)
        assert res.status_code == 200, f"{route} returned {res.status_code}"

    # Valid chart serves PNG
    img = client.get("/reports/roc_pr_curves.png")
    assert img.status_code == 200
    assert img.mimetype == "image/png"

    # Path traversal blocked
    traversal = client.get("/reports/..%2Fapp.py")
    assert traversal.status_code == 404


def test_predict_form_escapes_xss(client):
    payload = dict(VALID_TX)
    payload["type"] = "<script>alert(1)</script>"
    res = client.post("/predict", data=payload)
    assert res.status_code == 400
    assert b"<script>alert(1)</script>" not in res.data


def test_batch_csv_upload_and_download(client):
    csv_text = (
        "step,type,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest,isFraud\n"
        "120,PAYMENT,1850,24500,22650,0,0,0\n"
        "398,CASH_OUT,420000,420000,0,15000,435000,1\n"
    )
    res = client.post(
        "/batch",
        data={"file": (io.BytesIO(csv_text.encode("utf-8")), "sample.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    assert b"Batch Ground-Truth Evaluation" in res.data

    # Extract download link and fetch report
    html = res.get_data(as_text=True)
    marker = "/batch/download/"
    idx = html.index(marker)
    batch_id = html[idx + len(marker):].split('"')[0]
    dl = client.get(f"/batch/download/{batch_id}")
    assert dl.status_code == 200
    assert dl.mimetype == "text/csv"
    assert b"fraud_probability" in dl.data


def test_batch_csv_security_checks(client):
    # Non-CSV rejected
    bad_ext = client.post(
        "/batch",
        data={"file": (io.BytesIO(b"hello"), "evil.exe")},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400

    # Missing required columns rejected
    missing = client.post(
        "/batch",
        data={"file": (io.BytesIO(b"a,b,c\n1,2,3\n"), "bad.csv")},
        content_type="multipart/form-data",
    )
    assert missing.status_code == 400

    # Formula injection sanitizer
    assert sanitize_csv_cell("=CMD|' /C calc'!A0").startswith("'=")
    assert sanitize_csv_cell("+123").startswith("'+")
    assert sanitize_csv_cell("PAYMENT") == "PAYMENT"


def test_benchmarks_report_and_chart(client):
    res = client.get("/models")
    assert res.status_code == 200
    assert b"5-Set Feature Ablation Study" in res.data
    assert b"Experimental Only" in res.data

    img = client.get("/reports/benchmark_comparison.png")
    assert img.status_code == 200
    assert img.mimetype == "image/png"

    abl_img = client.get("/reports/ablation_comparison.png")
    assert abl_img.status_code == 200
    assert abl_img.mimetype == "image/png"


def test_replay_lifecycle_and_ground_truth_isolation(tmp_path):
    test_db = tmp_path / "test_cases.db"
    test_app = app_module.create_app(db_path=test_db)
    test_app.config["TESTING"] = True
    client = test_app.test_client()

    # Start replay at 250 tx/s
    r_start = client.post("/api/replay/start", json={"speed": 250})
    assert r_start.status_code == 200
    assert r_start.get_json()["status"] == "running"

    import time
    time.sleep(0.5)
    st = client.get("/api/replay/status").get_json()
    assert st["processed"] > 0
    assert st["total_rows"] == 5000

    # Calling start again must not break or spawn duplicate state
    r_start2 = client.post("/api/replay/start", json={"speed": 100})
    assert r_start2.status_code == 200
    assert r_start2.get_json()["target_tps"] == 100

    # Pause -> Resume -> Stop -> Restart
    assert client.post("/api/replay/pause").get_json()["status"] == "paused"
    assert client.post("/api/replay/resume").get_json()["status"] == "running"
    assert client.post("/api/replay/stop").get_json()["status"] == "stopped"
    assert client.post("/api/replay/restart", json={"speed": 50}).get_json()["status"] == "running"
    assert client.post("/api/replay/stop").get_json()["status"] == "stopped"

    # Monitoring page renders cleanly
    assert client.get("/monitoring").status_code == 200


def test_investigation_case_sqlite_persistence(tmp_path):
    from investigation_store import InvestigationStore

    db_file = tmp_path / "persist.db"
    test_app = app_module.create_app(db_path=db_file)
    test_app.config["TESTING"] = True
    client = test_app.test_client()

    # Create case via REST API
    create_res = client.post(
        "/api/cases",
        json={**FRAUD_LIKE_TX, "tx_id": "TX-TEST-001", "note": "Initial review"},
    )
    assert create_res.status_code == 201
    case = create_res.get_json()
    case_id = case["id"]
    assert case["status"] == "open"

    # Update status and add note
    assert client.post(f"/cases/{case_id}/status", data={"status": "reviewing", "note": "Checking"}).status_code == 302
    assert client.post(f"/cases/{case_id}/note", data={"note": "Escalated to analyst"}).status_code == 302
    assert client.post(f"/cases/{case_id}/status", data={"status": "confirmed_fraud"}).status_code == 302

    # Reload from brand-new store instance to prove SQLite persistence
    reloaded = InvestigationStore(db_path=db_file).get_case(case_id)
    assert reloaded is not None
    assert reloaded["status"] == "confirmed_fraud"
    assert len(reloaded["events"]) >= 4

    # Check investigations list & detail pages
    assert client.get("/investigations").status_code == 200
    detail = client.get(f"/cases/{case_id}")
    assert detail.status_code == 200
    assert b"Confirmed Fraud" in detail.data


def test_batch_csv_enforces_10k_row_limit(client):
    header = "step,type,amount,oldbalanceOrg,newbalanceOrig,oldbalanceDest,newbalanceDest\n"
    row = "120,PAYMENT,100,1000,900,0,0\n"
    too_big = (header + row * 10001).encode("utf-8")
    res = client.post(
        "/batch",
        data={"file": (io.BytesIO(too_big), "too_big.csv")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    assert b"10,000" in res.data
