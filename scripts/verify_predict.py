from pathlib import Path
import sys

# ensure project root is on sys.path when running from scripts/
PROJECT_ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(PROJECT_ROOT / "ml-service"))
import pandas as pd
import math
from fastapi.testclient import TestClient

import app.main as app_main
from app.predictor import predict_one


def load_one_validation_row():
    p = Path("data/processed/validation.csv")
    df = pd.read_csv(p)
    row = df.iloc[0].to_dict()
    cid = row.pop("customer_id", None)
    # remove target if present
    row.pop("churn", None)
    # convert NaNs to None
    for k, v in list(row.items()):
        if isinstance(v, float) and math.isnan(v):
            row[k] = None
    return cid, row


def main():
    with TestClient(app_main.app) as client:
        cid, features = load_one_validation_row()
        payload = {"customer_id": cid, "features": features}
        resp = client.post("/predict", json=payload)
        print("API status:", resp.status_code)
        print(resp.json())

        # direct prediction
        arts = app_main.app.state.artifacts
        direct = predict_one(arts, features)
        _report(resp, direct)


def _report(resp, direct):
    print("Direct prediction:", direct)

    api_prob = resp.json().get("calibrated_probability") or resp.json().get("raw_probability")
    direct_prob = direct.get("calibrated_probability") or direct.get("raw_probability")
    print("Difference:", abs(api_prob - direct_prob))


if __name__ == "__main__":
    main()
