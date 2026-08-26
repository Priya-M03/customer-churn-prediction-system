import sys
from pathlib import Path
import json

ROOT = Path(__file__).parents[1]
NODE_PAYLOAD = ROOT / 'node-service' / 'payload.json'
if not NODE_PAYLOAD.exists():
    print('payload.json missing; run make_payload_from_validation.py')
    sys.exit(2)
payload = json.load(open(NODE_PAYLOAD))
features = payload['features']

# import predictor from ml-service/app by adding ml-service to sys.path
import sys
sys.path.insert(0, str(ROOT / 'ml-service'))
from app.model_loader import load_model
from app.predictor import predict_one

model_dir = ROOT / 'ml-service' / 'model'
artifacts = load_model(model_dir)

direct = predict_one(artifacts, features)
print('DIRECT PREDICTION')
print(json.dumps(direct, indent=2))

# also print decision threshold from metadata
meta = artifacts.get('model_metadata') or {}
print('threshold:', meta.get('classification_threshold'))

# read node response file if exists
NODE_RESP_FILE = ROOT / 'node-service' / 'last_node_response.json'
if NODE_RESP_FILE.exists():
    print('\nNODE RESPONSE FILE FOUND:')
    print(NODE_RESP_FILE.read_text())
else:
    print('\nNo node response file present.')
