"""Step 1: read CICIoT2023 and keep a fair sample.

The full dataset is about 46 million rows and ~13 GB. We never unzip it.
We read each CSV straight from the zip (or folder) in chunks and keep up to
ROWS_PER_LABEL random rows for each of the 34 labels. Rare attacks are kept
whole, very common ones are cut down.

How the random sample works: every row gets a random number, and for each label
we keep the rows with the smallest numbers. This gives a fair random sample no
matter in which file a row sits.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .labels import clean_label

LABEL_COLUMN_NAMES = ("label", "Label", "LABEL")


def _list_csv_sources(source: Path):
    """Yield (name, opener) for every CSV in a zip file or folder."""
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(
            f"Dataset not found at {source}\n"
            "Pass the path to the CICIoT2023 CSV zip or folder, e.g.\n"
            '  python main.py prepare --data "C:\\Users\\you\\Downloads\\IOT\\CSV.zip"'
        )
    if source.is_file() and source.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(source)
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
        nested = sorted(n for n in zf.namelist() if n.lower().endswith(".zip"))
        if not names and nested:
            raise ValueError(
                f"{source.name} holds other zip files ({nested[:3]}...). "
                "Unzip the outer zip once and point --data at the inner CSV zip or folder."
            )
        for n in names:
            yield n, (lambda n=n: io.TextIOWrapper(zf.open(n), encoding="utf-8", errors="replace"))
    elif source.is_dir():
        csvs = [p for p in sorted(source.rglob("*.csv"))
                if config.ROOT not in p.resolve().parents]   # skip our own outputs CSVs
        for p in csvs:
            yield p.name, (lambda p=p: open(p, encoding="utf-8", errors="replace"))
        if not csvs:  # no loose CSVs: try zip files in that folder
            for z in sorted(source.glob("*.zip")):
                yield from _list_csv_sources(z)
    elif source.suffix.lower() == ".csv":
        yield source.name, (lambda: open(source, encoding="utf-8", errors="replace"))
    else:
        raise ValueError(f"Don't know how to read {source}. Give a .zip, a folder or a .csv")


def build_sample(source=config.DATA_SOURCE, rows_per_label=config.ROWS_PER_LABEL,
                 out_file=config.SAMPLE_FILE, chunksize=200_000, seed=config.SEED):
    """Read every CSV and save a sample with up to rows_per_label rows per label."""
    rng = np.random.default_rng(seed)
    kept = {}          # label -> DataFrame with a '_key' column
    files = list(_list_csv_sources(source))
    if not files:
        raise ValueError(f"No CSV files found in {source}")
    print(f"Found {len(files)} CSV files. Reading them in chunks (this can take a while)...")

    total = 0
    for i, (name, opener) in enumerate(files, 1):
        with opener() as fh:
            for chunk in pd.read_csv(fh, chunksize=chunksize, low_memory=False):
                label_col = next((c for c in LABEL_COLUMN_NAMES if c in chunk.columns), None)
                if label_col is None:
                    raise ValueError(f"{name} has no 'label' column. Columns: {list(chunk.columns)[:10]}...")
                chunk = chunk.rename(columns={label_col: "label"})
                chunk.columns = [c.strip() for c in chunk.columns]
                chunk["label"] = chunk["label"].map(clean_label)
                chunk["_key"] = rng.random(len(chunk))
                total += len(chunk)
                for label, part in chunk.groupby("label", sort=False):
                    if label in kept:
                        part = pd.concat([kept[label], part], ignore_index=True)
                    if len(part) > rows_per_label:
                        part = part.nsmallest(rows_per_label, "_key")
                    kept[label] = part
        print(f"  [{i}/{len(files)}] {name}: {total:,} rows read so far, {len(kept)} labels seen")

    sample = pd.concat(kept.values(), ignore_index=True).drop(columns="_key")
    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(out_file, index=False)

    counts = sample["label"].value_counts()
    print(f"\nRead {total:,} rows in total. Saved {len(sample):,} rows to {out_file}")
    print(f"{len(counts)} labels. Smallest: {counts.idxmin()} ({counts.min():,} rows)")
    return sample


def load_sample(path=config.SAMPLE_FILE):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run:  python main.py prepare --data <zip>")
    return pd.read_parquet(path)


def feature_columns(df):
    """All numeric columns except the label (should be the 46 CICIoT2023 features)."""
    return [c for c in df.columns if c != "label" and pd.api.types.is_numeric_dtype(df[c])]


def clean_features(X: pd.DataFrame) -> pd.DataFrame:
    """Replace infinite values and missing values so models don't crash."""
    X = X.astype("float64").replace([np.inf, -np.inf], np.nan)
    return X.fillna(0.0)
