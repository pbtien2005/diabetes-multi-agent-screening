"""Export the same downloaded dataset for inspection; no training preprocessing."""
from pathlib import Path
from zipfile import ZipFile
import json
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / 'outputs' / 'dataset_view_20261105'
out.mkdir(parents=True, exist_ok=True)
csv_path = out / 'brfss_2025_full.csv'
columns = ['_STATE', '_AGE80', 'SEXVAR', '_BMI5', 'EXERANY2', 'SMOKE100', 'DIABETE4', 'PREDIAB2']
total = 0
with csv_path.open('w', encoding='utf-8-sig', newline='') as target:
    with ZipFile(root / 'data/raw/LLCP2025XPT.zip') as archive:
        member = next(n for n in archive.namelist() if n.strip().upper().endswith('.XPT'))
        with archive.open(member) as source:
            with pd.read_sas(source, format='xport', chunksize=25000, encoding='utf-8') as reader:
                for chunk in reader:
                    chunk.to_csv(target, index=False, header=(total == 0))
                    total += len(chunk)
assert total == 356158, total
with csv_path.open(encoding='utf-8-sig', newline='') as check:
    import csv
    rows = csv.reader(check)
    assert len(next(rows)) == 283
    assert sum(1 for _ in rows) == total
print(json.dumps({'rows': total, 'columns': 283, 'csv_bytes': csv_path.stat().st_size}))
