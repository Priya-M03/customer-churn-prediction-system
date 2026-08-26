r"""
Run in the project venv:
    python diagnose_feature_names.py path\to\ml-service\model\lightgbm_model.txt

Checks the raw file on disk directly (no lightgbm needed for this part),
then loads it through lightgbm.Booster and compares. Tells you exactly
where the mismatch is coming from.
"""

import sys

path = sys.argv[1] if len(sys.argv) > 1 else "ml-service/model/lightgbm_model.txt"

print(f"Checking file: {path}\n")

# --- Step A: read the raw file directly, no lightgbm involved ---
with open(path, "r") as f:
    lines = f.readlines()

feature_line = None
for line in lines:
    if line.startswith("feature_names="):
        feature_line = line.strip()
        break

if feature_line is None:
    print("PROBLEM: no 'feature_names=' line found in this file at all.")
    sys.exit(1)

raw_names = feature_line[len("feature_names="):].split(" ")
print(f"[RAW FILE] feature_names= line has {len(raw_names)} names")
print(f"[RAW FILE] first 5: {raw_names[:5]}")
print(f"[RAW FILE] contains 'Column_0': {'Column_0' in raw_names}")
print()

# --- Step B: load through lightgbm and check what it reports ---
try:
    import lightgbm as lgb
except ImportError:
    print("lightgbm not installed in this environment - stopping after raw file check.")
    sys.exit(0)

booster = lgb.Booster(model_file=path)
loaded_names = booster.feature_name()
print(f"[LOADED BOOSTER] feature_name() returns {len(loaded_names)} names")
print(f"[LOADED BOOSTER] first 5: {loaded_names[:5]}")
print(f"[LOADED BOOSTER] contains 'Column_0': {'Column_0' in loaded_names}")
print()

if raw_names == loaded_names:
    print("MATCH: the file on disk and what LightGBM loaded agree.")
    if "Column_0" in loaded_names:
        print("-> The file on disk genuinely still has Column_N names. "
              "The fixed file was not actually written to this path.")
    else:
        print("-> Everything is correct.")
else:
    print("MISMATCH: the file on disk does NOT match what LightGBM reports.")
    print("-> This points to lightgbm reading a cached/different copy, "
          "or a stale .pyc/import issue. Check for a second lightgbm_model.txt "
          "elsewhere on your PYTHONPATH or working directory.")
