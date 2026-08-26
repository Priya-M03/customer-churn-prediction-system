import pandas as pd
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
VAL = ROOT / 'data' / 'processed' / 'validation.csv'
OUT = ROOT / 'node-service' / 'payload.json'

# read validation.csv
df = pd.read_csv(VAL)
# choose first real customer (index 0)
row = df.iloc[0].to_dict()
cid = row.pop('customer_id')
# remove churn target
row.pop('churn', None)
# convert NaN to None
for k, v in list(row.items()):
    if pd.isna(v):
        row[k] = None

payload = {'customer_id': cid, 'features': row}
with OUT.open('w', encoding='utf-8') as f:
    json.dump(payload, f, indent=2)
print('Wrote payload to', OUT)
print('Customer id:', cid)
