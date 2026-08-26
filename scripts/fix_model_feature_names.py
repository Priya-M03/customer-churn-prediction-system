import json
from pathlib import Path
import sys

base = Path('ml-service/model')
fm_path = base / 'feature_metadata.json'
model_path = base / 'lightgbm_model.txt'
if not fm_path.exists():
    print('feature_metadata.json not found', file=sys.stderr); sys.exit(2)
if not model_path.exists():
    print('lightgbm_model.txt not found', file=sys.stderr); sys.exit(2)

fm = json.loads(fm_path.read_text(encoding='utf-8'))
names = fm.get('output_feature_order') or fm.get('output_feature_names') or fm.get('output_feature_columns')
if not names:
    print('could not find feature names in feature_metadata.json', file=sys.stderr); sys.exit(3)

txt = model_path.read_text(encoding='utf-8')
lines = txt.splitlines()
for i,line in enumerate(lines):
    if line.startswith('feature_names='):
        lines[i] = 'feature_names=' + ' '.join(names)
        break
else:
    # fallback: insert after the objective line
    for i,line in enumerate(lines):
        if line.startswith('objective='):
            lines.insert(i+1, 'feature_names=' + ' '.join(names))
            break

model_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('updated', model_path)
