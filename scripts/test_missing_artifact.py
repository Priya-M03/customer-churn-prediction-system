import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(PROJECT_ROOT / "ml-service"))

from fastapi.testclient import TestClient
import app.main as app_main
import pandas as pd

def main():
    # Trigger real startup (loads artifacts normally) before simulating loss.
    with TestClient(app_main.app):
        pass
    cid = pd.read_csv(PROJECT_ROOT / "data/processed/validation.csv").iloc[0]["customer_id"]
    features = pd.read_csv(PROJECT_ROOT / "data/processed/validation.csv").iloc[0].to_dict()
    features.pop("customer_id", None)
    features.pop("churn", None)
    # replace NaN with None for JSON
    for k, v in list(features.items()):
        if pd.isna(v):
            features[k] = None

    # simulate missing artifacts
    app_main.app.state.artifacts = {}
    client = TestClient(app_main.app)
    resp = client.post('/predict', json={"customer_id": cid, "features": features})
    print(resp.status_code)
    print(resp.text)

if __name__ == '__main__':
    main()
