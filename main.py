from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "generated"
OUT.mkdir(exist_ok=True)
metrics = []

def measure(name, filename, write, read):
    path = OUT / filename
    start = perf_counter()
    write(path)
    written = perf_counter() - start
    start = perf_counter()
    result = read(path)
    metrics.append((name, path.stat().st_size, written, perf_counter() - start))
    return result

# 1. DataFrame
ids = np.arange(10000)
df = pd.DataFrame(dict(id=ids, name=[f"Employee {i}" for i in ids],
    age=20 + ids % 45, salary=50000.0 + ids % 5000,
    department=np.take(["IT", "HR", "Sales"], ids % 3),
    hiredate=pd.date_range("2000-01-01", periods=len(ids)).astype("datetime64[ns]"),
    is_active=ids % 5 != 0))
# Keep a plain text dtype for the HDF5 round trip.
df = df.astype({"name": object, "department": object})

# 2. CSV
csv = measure("CSV", "employees.csv", lambda p: df.to_csv(p, index=False), pd.read_csv)
measure("CSV with index", "employees_index.csv", df.to_csv, pd.read_csv)
print(csv.dtypes)
print(pd.read_csv(OUT / "employees.csv", dtype={"id": "int32"},
                  parse_dates=["hiredate"], usecols=["id", "hiredate"]).dtypes)

# 3. JSON
nested = pd.DataFrame({"name": ["Anna", "Pavel"], "skills": [
    [{"skill": "Python", "level": 3}, {"skill": "SQL", "level": 2}],
    [{"skill": "Excel", "level": 4}]]})
for orient in ("records", "columns", "index", "split"):
    filename = f"skills_{orient}.json"
    measure(f"JSON skills {orient}", filename, lambda p: nested.to_json(p, orient=orient),
            lambda p: pd.read_json(p, orient=orient))
    print(orient, (OUT / filename).stat().st_size, json.loads((OUT / filename).read_text()))
records = json.loads((OUT / "skills_records.json").read_text())
print(pd.json_normalize(records, record_path="skills", meta="name"))
measure("JSON employees", "employees.json",
        lambda p: df.to_json(p, orient="records", date_format="iso"),
        lambda p: pd.read_json(p, orient="records", convert_dates=["hiredate"]))

# 4. Parquet
for codec in ("snappy", "gzip", "brotli"):
    loaded = measure(f"Parquet {codec}", f"employees_{codec}.parquet",
                     lambda p: df.to_parquet(p, compression=codec, index=False), pd.read_parquet)
    print(codec, loaded.dtypes)
    pd.testing.assert_frame_equal(loaded.astype({"name": object, "department": object}), df)
print(pd.read_parquet(OUT / "employees_snappy.parquet", columns=["id", "salary"]).head())

# 5. HDF5
agg = df.groupby("department")[["salary"]].mean()

def write_hdf(path, fmt):
    with pd.HDFStore(path, mode="w") as store:
        store.put("employees", df, format=fmt,
                  data_columns=["department"] if fmt == "table" else None)
        store.put("department_summary", agg, format=fmt)

for fmt in ("fixed", "table"):
    filename = f"employees_{fmt}.h5"
    measure(f"HDF5 {fmt}", filename, lambda p: write_hdf(p, fmt),
            lambda p: pd.read_hdf(p, key="employees"))
print(pd.read_hdf(OUT / "employees_table.h5", key="department_summary"))
print(pd.read_hdf(OUT / "employees_table.h5", key="employees",
                  where="department == 'IT'", columns=["id", "department"]).head())

# 6. Итоговое сравнение
report = pd.DataFrame(metrics, columns=["format", "bytes", "write_s", "read_s"])
print(report.to_string(index=False))
report.to_csv(OUT / "comparison.csv", index=False)
print("Аналитика: Parquet. Обмен: CSV для таблиц, JSON для вложенных данных. "
      "Научные расчёты: HDF5 для хранения наборов под разными ключами и выборочного чтения.")
