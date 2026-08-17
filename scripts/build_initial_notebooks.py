import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)


def markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip().splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip().splitlines(keepends=True),
    }


def write_notebook(path: Path, cells: list[dict]) -> None:
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "pygments_lexer": "ipython3",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")


common_imports = r"""
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent

pd.set_option("display.max_columns", 120)
pd.set_option("display.float_format", lambda value: f"{value:,.3f}")
"""


write_notebook(
    NOTEBOOK_DIR / "00_extract_scope_split.ipynb",
    [
        markdown(
            """
# 00. Extract NYC311 Workforce Demand Scope and Split Chronologically

This notebook creates a compact, leakage-safe working dataset from the full NYC 311 service request CSV.

The source CSV is intentionally kept outside Git. The notebook streams the file in chunks, keeps a recent workforce-demand window, selects operationally relevant columns, and writes chronological train, validation, and holdout splits.
"""
        ),
        code(
            common_imports
            + r"""
SOURCE_FILE = Path(r"C:\Users\ahnuc\Desktop\JPMorganChase\NYC311_data_demand_forcasting\311_Service_Requests.csv")
SPLIT_DIR = PROJECT_ROOT / "data" / "interim" / "nyc311_raw_split"
REPORT_DIR = PROJECT_ROOT / "reports" / "nyc311" / "data_preparation"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

assert SOURCE_FILE.exists(), f"Missing source file: {SOURCE_FILE}"
print(f"Source size: {SOURCE_FILE.stat().st_size / 1e9:.2f} GB")
"""
        ),
        markdown(
            """
## 0.2 Scope and split definitions

The project models recent operational demand. The split is chronological so future demand patterns are not used to train or tune earlier forecasts.

- Training: 2025-01-01 through 2026-05-31
- Validation: 2026-06-01 through 2026-07-15
- Holdout: 2026-07-16 through 2026-08-14

Notebook 00 may write holdout rows but must not inspect holdout demand distributions.
"""
        ),
        code(
            r"""
ANALYSIS_START = pd.Timestamp("2025-01-01 00:00:00")
TRAIN_END = pd.Timestamp("2026-05-31 23:59:59")
VALIDATION_END = pd.Timestamp("2026-07-15 23:59:59")
ANALYSIS_END = pd.Timestamp("2026-08-14 23:59:59")
CHUNK_SIZE = 300_000
NYC_DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"

USE_COLUMNS = [
    "Unique Key",
    "Created Date",
    "Closed Date",
    "Agency",
    "Agency Name",
    "Problem (formerly Complaint Type)",
    "Problem Detail (formerly Descriptor)",
    "Location Type",
    "Incident Zip",
    "City",
    "Status",
    "Community Board",
    "Borough",
    "Open Data Channel Type",
    "Latitude",
    "Longitude",
]

RENAME_COLUMNS = {
    "Unique Key": "unique_key",
    "Created Date": "created_date",
    "Closed Date": "closed_date",
    "Agency": "agency",
    "Agency Name": "agency_name",
    "Problem (formerly Complaint Type)": "problem",
    "Problem Detail (formerly Descriptor)": "problem_detail",
    "Location Type": "location_type",
    "Incident Zip": "incident_zip",
    "City": "city",
    "Status": "status",
    "Community Board": "community_board",
    "Borough": "borough",
    "Open Data Channel Type": "open_data_channel_type",
    "Latitude": "latitude",
    "Longitude": "longitude",
}
"""
        ),
        code(
            r"""
for path in SPLIT_DIR.glob("*.csv"):
    path.unlink()

split_audit = {
    name: {"rows": 0, "min_created": None, "max_created": None}
    for name in ["train", "validation", "holdout"]
}
headers = {name: True for name in split_audit}
source_rows = 0
window_rows = 0

for chunk_number, chunk in enumerate(
    pd.read_csv(SOURCE_FILE, usecols=USE_COLUMNS, chunksize=CHUNK_SIZE, low_memory=False),
    start=1,
):
    source_rows += len(chunk)
    chunk = chunk.rename(columns=RENAME_COLUMNS)
    created = pd.to_datetime(chunk["created_date"], format=NYC_DATE_FORMAT, errors="coerce")
    window_mask = created.between(ANALYSIS_START, ANALYSIS_END, inclusive="both")
    selected = chunk.loc[window_mask].copy()
    if selected.empty:
        if chunk_number % 25 == 0:
            print(f"Scanned chunk {chunk_number:,}; selected {window_rows:,} rows so far.")
        continue

    selected["created_date"] = pd.to_datetime(selected["created_date"], format=NYC_DATE_FORMAT, errors="coerce")
    selected["closed_date"] = pd.to_datetime(selected["closed_date"], format=NYC_DATE_FORMAT, errors="coerce")
    window_rows += len(selected)

    assignments = {
        "train": selected["created_date"].le(TRAIN_END),
        "validation": selected["created_date"].gt(TRAIN_END)
        & selected["created_date"].le(VALIDATION_END),
        "holdout": selected["created_date"].gt(VALIDATION_END),
    }

    for split, mask in assignments.items():
        part = selected.loc[mask].copy()
        if part.empty:
            continue
        output = SPLIT_DIR / f"{split}.csv"
        part.to_csv(output, mode="a", header=headers[split], index=False)
        headers[split] = False
        split_audit[split]["rows"] += len(part)
        current_min = part["created_date"].min()
        current_max = part["created_date"].max()
        split_audit[split]["min_created"] = (
            current_min
            if split_audit[split]["min_created"] is None
            else min(split_audit[split]["min_created"], current_min)
        )
        split_audit[split]["max_created"] = (
            current_max
            if split_audit[split]["max_created"] is None
            else max(split_audit[split]["max_created"], current_max)
        )

    if chunk_number % 25 == 0:
        print(f"Scanned chunk {chunk_number:,}; selected {window_rows:,} rows so far.")

manifest = pd.DataFrame(
    [
        {
            "split": split,
            "rows": values["rows"],
            "min_created": values["min_created"],
            "max_created": values["max_created"],
        }
        for split, values in split_audit.items()
    ]
)
manifest.to_csv(REPORT_DIR / "raw_split_manifest.csv", index=False)
pd.DataFrame(
    [{"source_rows_scanned": source_rows, "rows_in_analysis_window": window_rows}]
).to_csv(REPORT_DIR / "source_scope_audit.csv", index=False)

display(manifest)
"""
        ),
        code(
            r"""
assert split_audit["train"]["max_created"] <= TRAIN_END
assert split_audit["validation"]["min_created"] > TRAIN_END
assert split_audit["validation"]["max_created"] <= VALIDATION_END
assert split_audit["holdout"]["min_created"] > VALIDATION_END
print("Chronological boundaries verified. Do not inspect holdout demand distributions until final evaluation.")
"""
        ),
    ],
)


write_notebook(
    NOTEBOOK_DIR / "01_data_cleaning.ipynb",
    [
        markdown(
            """
# 01. Deterministic Cleaning and Hourly Demand Table

This notebook cleans the scoped NYC311 records and builds the hourly demand table used by later forecasting notebooks.

The forecasting target is created by aggregation:

`request_count = count of service requests created per hour and borough`
"""
        ),
        code(
            common_imports
            + r"""
INPUT_DIR = PROJECT_ROOT / "data" / "interim" / "nyc311_raw_split"
CLEAN_DIR = PROJECT_ROOT / "data" / "interim" / "nyc311_cleaned"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "nyc311_hourly_demand"
REPORT_DIR = PROJECT_ROOT / "reports" / "nyc311" / "data_preparation"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
"""
        ),
        markdown(
            """
## 1.2 Cleaning policy

- Parse created and closed timestamps.
- Remove rows with invalid created timestamps.
- Remove duplicate `unique_key` values within each split.
- Keep only the five NYC boroughs for borough-level workforce forecasting.
- Standardize missing categorical values as `UNKNOWN`.
- Preserve latitude/longitude but flag invalid coordinates rather than requiring them.
- Derive created-hour, date, hour, weekday, month, weekend, and resolution-time fields.
"""
        ),
        code(
            r"""
VALID_BOROUGHS = ["BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND"]


def clean_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    input_rows = len(frame)
    result = frame.copy()
    result["created_date"] = pd.to_datetime(result["created_date"], errors="coerce")
    result["closed_date"] = pd.to_datetime(result["closed_date"], errors="coerce")
    invalid_created = result["created_date"].isna()
    result = result.loc[~invalid_created].copy()

    duplicate_rows = result.duplicated("unique_key").sum()
    result = result.drop_duplicates("unique_key").copy()

    for column in [
        "agency",
        "agency_name",
        "problem",
        "problem_detail",
        "location_type",
        "city",
        "status",
        "community_board",
        "borough",
        "open_data_channel_type",
    ]:
        result[column] = result[column].fillna("UNKNOWN").astype(str).str.strip()

    result["borough"] = result["borough"].str.upper()
    invalid_borough = ~result["borough"].isin(VALID_BOROUGHS)
    result = result.loc[~invalid_borough].copy()

    result["incident_zip"] = (
        result["incident_zip"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.extract(r"(\d{5})", expand=False)
        .fillna("UNKNOWN")
    )
    result["latitude"] = pd.to_numeric(result["latitude"], errors="coerce")
    result["longitude"] = pd.to_numeric(result["longitude"], errors="coerce")
    result["has_valid_location"] = result["latitude"].between(40, 42) & result["longitude"].between(-75, -72)

    result["created_hour"] = result["created_date"].dt.floor("h")
    result["created_day"] = result["created_date"].dt.floor("D")
    result["hour"] = result["created_date"].dt.hour
    result["day_of_week"] = result["created_date"].dt.day_name()
    result["day_of_week_num"] = result["created_date"].dt.dayofweek
    result["month"] = result["created_date"].dt.month
    result["is_weekend"] = result["day_of_week_num"].ge(5).astype(int)

    resolution = (result["closed_date"] - result["created_date"]).dt.total_seconds() / 3600
    result["resolution_hours"] = resolution.where(resolution.ge(0))

    audit = {
        "input_rows": input_rows,
        "invalid_created_rows": int(invalid_created.sum()),
        "duplicate_rows": int(duplicate_rows),
        "invalid_borough_rows": int(invalid_borough.sum()),
        "output_rows": len(result),
        "valid_location_rate": float(result["has_valid_location"].mean()) if len(result) else np.nan,
    }
    return result, audit


def hourly_grid(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby(["created_hour", "borough"], as_index=False)
        .agg(
            request_count=("unique_key", "size"),
            phone_requests=("open_data_channel_type", lambda values: values.eq("PHONE").sum()),
            online_requests=("open_data_channel_type", lambda values: values.eq("ONLINE").sum()),
            mobile_requests=("open_data_channel_type", lambda values: values.eq("MOBILE").sum()),
            median_resolution_hours=("resolution_hours", "median"),
        )
    )
    hours = pd.date_range(grouped["created_hour"].min(), grouped["created_hour"].max(), freq="h")
    index = pd.MultiIndex.from_product([hours, VALID_BOROUGHS], names=["created_hour", "borough"])
    complete = grouped.set_index(["created_hour", "borough"]).reindex(index).reset_index()
    for column in ["request_count", "phone_requests", "online_requests", "mobile_requests"]:
        complete[column] = complete[column].fillna(0).astype(int)
    complete["median_resolution_hours"] = complete["median_resolution_hours"].fillna(0)
    complete["hour"] = complete["created_hour"].dt.hour
    complete["day_of_week"] = complete["created_hour"].dt.day_name()
    complete["day_of_week_num"] = complete["created_hour"].dt.dayofweek
    complete["month"] = complete["created_hour"].dt.month
    complete["is_weekend"] = complete["day_of_week_num"].ge(5).astype(int)
    return complete
"""
        ),
        code(
            r"""
audits = []
cleaned_parts = []

for split in ["train", "validation", "holdout"]:
    frame = pd.read_csv(INPUT_DIR / f"{split}.csv", low_memory=False)
    cleaned, audit = clean_split(frame)
    audit["split"] = split
    audits.append(audit)
    cleaned.to_csv(CLEAN_DIR / f"{split}.csv", index=False)
    hourly = hourly_grid(cleaned)
    hourly.to_csv(PROCESSED_DIR / f"{split}.csv", index=False)
    cleaned_parts.append(cleaned.assign(split=split))
    print(f"{split}: {len(frame):,} raw rows -> {len(cleaned):,} cleaned rows -> {len(hourly):,} hourly borough rows")

cleaning_audit = pd.DataFrame(audits)[
    [
        "split",
        "input_rows",
        "invalid_created_rows",
        "duplicate_rows",
        "invalid_borough_rows",
        "output_rows",
        "valid_location_rate",
    ]
]
cleaning_audit.to_csv(REPORT_DIR / "cleaning_audit.csv", index=False)
display(cleaning_audit)
"""
        ),
        code(
            r"""
train = pd.read_csv(CLEAN_DIR / "train.csv", low_memory=False)
quality = pd.DataFrame(
    {
        "dtype": train.dtypes.astype(str),
        "missing_rate": train.isna().mean(),
        "unique_values": train.nunique(dropna=True),
    }
).sort_values(["missing_rate", "unique_values"], ascending=[False, False])
quality.to_csv(REPORT_DIR / "training_quality_report.csv")
display(quality.head(20))
"""
        ),
    ],
)


write_notebook(
    NOTEBOOK_DIR / "02_detailed_eda.ipynb",
    [
        markdown(
            """
# 02. Detailed Training-Only EDA

This notebook summarizes demand patterns using only the training split. The holdout remains untouched.
"""
        ),
        code(
            common_imports
            + r"""
CLEAN_DIR = PROJECT_ROOT / "data" / "interim" / "nyc311_cleaned"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "nyc311_hourly_demand"
REPORT_DIR = PROJECT_ROOT / "reports" / "nyc311" / "eda"
IMAGE_DIR = PROJECT_ROOT / "docs" / "images"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(CLEAN_DIR / "train.csv", low_memory=False, parse_dates=["created_date", "closed_date", "created_hour", "created_day"])
hourly = pd.read_csv(PROCESSED_DIR / "train.csv", low_memory=False, parse_dates=["created_hour"])
print(f"Training requests: {len(train):,}")
print(f"Training hourly borough rows: {len(hourly):,}")
"""
        ),
        code(
            r"""
borough_summary = (
    train.groupby("borough", as_index=False)
    .agg(
        requests=("unique_key", "size"),
        valid_location_rate=("has_valid_location", "mean"),
        median_resolution_hours=("resolution_hours", "median"),
    )
    .sort_values("requests", ascending=False)
)
borough_summary["request_share"] = borough_summary["requests"] / borough_summary["requests"].sum()
borough_summary.to_csv(REPORT_DIR / "demand_by_borough.csv", index=False)
display(borough_summary)
"""
        ),
        code(
            r"""
channel_summary = (
    train.groupby("open_data_channel_type", as_index=False)
    .agg(requests=("unique_key", "size"))
    .sort_values("requests", ascending=False)
)
channel_summary["request_share"] = channel_summary["requests"] / channel_summary["requests"].sum()
channel_summary.to_csv(REPORT_DIR / "demand_by_channel.csv", index=False)
display(channel_summary)
"""
        ),
        code(
            r"""
problem_summary = (
    train.groupby("problem", as_index=False)
    .agg(
        requests=("unique_key", "size"),
        median_resolution_hours=("resolution_hours", "median"),
    )
    .sort_values("requests", ascending=False)
    .head(30)
)
problem_summary["request_share"] = problem_summary["requests"] / len(train)
problem_summary.to_csv(REPORT_DIR / "top_problem_demand.csv", index=False)
display(problem_summary.head(15))
"""
        ),
        code(
            r"""
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
hourly_profile = (
    hourly.groupby(["day_of_week", "hour"], as_index=False)
    .agg(mean_requests=("request_count", "mean"), p90_requests=("request_count", lambda x: x.quantile(0.9)))
)
hourly_profile["day_of_week"] = pd.Categorical(hourly_profile["day_of_week"], weekday_order, ordered=True)
hourly_profile = hourly_profile.sort_values(["day_of_week", "hour"])
hourly_profile.to_csv(REPORT_DIR / "hourly_profile.csv", index=False)

borough_hourly_profile = (
    hourly.groupby(["borough", "day_of_week", "hour"], as_index=False)
    .agg(mean_requests=("request_count", "mean"), p90_requests=("request_count", lambda x: x.quantile(0.9)))
)
borough_hourly_profile["day_of_week"] = pd.Categorical(borough_hourly_profile["day_of_week"], weekday_order, ordered=True)
borough_hourly_profile = borough_hourly_profile.sort_values(["borough", "day_of_week", "hour"])
borough_hourly_profile.to_csv(REPORT_DIR / "borough_hourly_profile.csv", index=False)
display(hourly_profile.head(12))
"""
        ),
        code(
            r"""
daily_demand = (
    train.groupby(["created_day", "borough"], as_index=False)
    .agg(requests=("unique_key", "size"))
    .sort_values(["created_day", "borough"])
)
daily_demand.to_csv(REPORT_DIR / "daily_demand_by_borough.csv", index=False)

heatmap = (
    hourly.groupby(["borough", "day_of_week", "hour"], as_index=False)["request_count"].mean()
    .pivot_table(index=["borough", "day_of_week"], columns="hour", values="request_count", fill_value=0)
    .reset_index()
)
heatmap.to_csv(REPORT_DIR / "demand_heatmap_matrix.csv", index=False)
display(heatmap.head())
"""
        ),
        code(
            r"""
def write_bar_svg(table: pd.DataFrame, label_col: str, value_col: str, path: Path, title: str) -> None:
    table = table[[label_col, value_col]].copy()
    width, height = 900, 420
    left, top, bar_h, gap = 190, 60, 38, 18
    max_value = table[value_col].max()
    rows = []
    for idx, row in table.iterrows():
        y = top + idx * (bar_h + gap)
        bar_w = int((width - left - 80) * row[value_col] / max_value)
        rows.append(f'<text x="10" y="{y + 25}" font-size="16">{row[label_col]}</text>')
        rows.append(f'<rect x="{left}" y="{y}" width="{bar_w}" height="{bar_h}" fill="#2563EB"/>')
        rows.append(f'<text x="{left + bar_w + 8}" y="{y + 25}" font-size="15">{int(row[value_col]):,}</text>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="white"/>
<text x="10" y="32" font-size="22" font-family="Arial" font-weight="bold">{title}</text>
<g font-family="Arial">{''.join(rows)}</g>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def write_line_svg(table: pd.DataFrame, path: Path, title: str) -> None:
    citywide = table.groupby("hour", as_index=False)["mean_requests"].sum().sort_values("hour")
    width, height = 900, 460
    left, right, top, bottom = 70, 30, 60, 60
    x_span = width - left - right
    y_span = height - top - bottom
    max_y = citywide["mean_requests"].max()
    points = []
    for _, row in citywide.iterrows():
        x = left + x_span * row["hour"] / 23
        y = top + y_span * (1 - row["mean_requests"] / max_y)
        points.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(points)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="white"/>
<text x="20" y="34" font-size="22" font-family="Arial" font-weight="bold">{title}</text>
<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#111827"/>
<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#111827"/>
<polyline points="{polyline}" fill="none" stroke="#2563EB" stroke-width="4"/>
<g font-family="Arial" font-size="13">
<text x="{left}" y="{height-25}">0</text>
<text x="{left + x_span/2 - 8}" y="{height-25}">12</text>
<text x="{width-right-18}" y="{height-25}">23</text>
<text x="18" y="{top+8}">{max_y:,.0f}</text>
<text x="18" y="{height-bottom}">0</text>
</g>
</svg>'''
    path.write_text(svg, encoding="utf-8")


write_bar_svg(borough_summary, "borough", "requests", IMAGE_DIR / "demand-by-borough.svg", "Training Demand by Borough")
write_line_svg(hourly_profile, IMAGE_DIR / "citywide-hourly-demand-profile.svg", "Average Citywide Hourly Demand Profile")
print(f"Saved figures to {IMAGE_DIR}")
"""
        ),
    ],
)

(NOTEBOOK_DIR / "README.md").write_text(
    """# Notebook execution order

Run from the project root with the project kernel selected in VS Code.

1. `00_extract_scope_split.ipynb`
2. `01_data_cleaning.ipynb`
3. `02_detailed_eda.ipynb`

Notebook 00 writes the chronological holdout but does not inspect holdout demand distributions.
Notebook 02 uses only the training split for exploratory analysis.
""",
    encoding="utf-8",
)

print(f"Built notebooks in {NOTEBOOK_DIR}")
