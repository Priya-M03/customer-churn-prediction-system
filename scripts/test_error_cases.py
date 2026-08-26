import sys
from pathlib import Path
import json
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).parents[1].resolve()
sys.path.insert(0, str(PROJECT_ROOT / "ml-service"))

import app.main as app_main
import pandas as pd


def load_sample():
    df = pd.read_csv(PROJECT_ROOT / "data/processed/validation.csv")
    row = df.iloc[0].to_dict()
    cid = row.pop("customer_id", None)
    row.pop("churn", None)
    for k, v in list(row.items()):
        if isinstance(v, float) and pd.isna(v):
            row[k] = None
    return cid, row


def run():
    with TestClient(app_main.app) as client:
        cid, sample = load_sample()
        _run_cases(client, cid, sample)


def _run_cases(client, cid, sample):

    cases = []
    # 1. valid
    cases.append(("valid", {"customer_id": cid, "features": sample}))
    # 2. missing required field -> remove 'age'
    s2 = dict(sample)
    s2.pop('age', None)
    cases.append(("missing_field", {"customer_id": cid, "features": s2}))
    # 3. invalid categorical value
    s3 = dict(sample)
    s3['contract'] = 'invalid_contract'
    cases.append(("invalid_categorical", {"customer_id": cid, "features": s3}))
    # 4. invalid numeric value
    s4 = dict(sample)
    s4['age'] = 'not_a_number'
    cases.append(("invalid_numeric", {"customer_id": cid, "features": s4}))
    # 5. missing optional numeric: pick an engineered optional? we'll set to None
    s5 = dict(sample)
    s5['annual_income'] = None
    cases.append(("missing_optional_numeric", {"customer_id": cid, "features": s5}))
    # 6. extra unexpected field
    s6 = dict(sample)
    s6['unexpected'] = 1
    cases.append(("extra_field", {"customer_id": cid, "features": s6}))

    results = {}
    for name, payload in cases:
        r = client.post('/predict', json=payload)
        results[name] = {'status': r.status_code, 'body': r.json() if r.status_code == 200 else r.text}

    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    run()
