import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"


ANNOTATED_SOURCES = {
    ("00_extract_scope_split.ipynb", 1): r'''
# Import only the core libraries needed for early data preparation.
# pathlib keeps file paths readable and portable across Windows/macOS/Linux.
from pathlib import Path

import numpy as np
import pandas as pd

# Resolve the project root so this notebook can run from either:
# 1) the repository root, or
# 2) inside the notebooks/ folder in VS Code or Jupyter.
PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent

# Make notebook tables easier to inspect while reviewing EDA outputs.
pd.set_option("display.max_columns", 120)
pd.set_option("display.float_format", lambda value: f"{value:,.3f}")

# The raw NYC311 CSV is intentionally outside the Git project because it is very large.
# Git should contain reproducible code and compact outputs, not the 15+ GB source file.
SOURCE_FILE = Path(r"C:\Users\ahnuc\Desktop\JPMorganChase\NYC311_data_demand_forcasting\311_Service_Requests.csv")

# data/interim stores working files that can be regenerated from the raw source.
# reports/ stores small audit files that explain what happened during extraction.
SPLIT_DIR = PROJECT_ROOT / "data" / "interim" / "nyc311_raw_split"
REPORT_DIR = PROJECT_ROOT / "reports" / "nyc311" / "data_preparation"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Fail early if the local source file is missing, instead of creating empty outputs.
assert SOURCE_FILE.exists(), f"Missing source file: {SOURCE_FILE}"
print(f"Source size: {SOURCE_FILE.stat().st_size / 1e9:.2f} GB")
''',
    ("00_extract_scope_split.ipynb", 3): r'''
# Define a recent modeling window that is large enough for seasonality and trend,
# but still focused on current operational demand patterns.
ANALYSIS_START = pd.Timestamp("2025-01-01 00:00:00")
TRAIN_END = pd.Timestamp("2026-05-31 23:59:59")
VALIDATION_END = pd.Timestamp("2026-07-15 23:59:59")
ANALYSIS_END = pd.Timestamp("2026-08-14 23:59:59")

# Read the full CSV in chunks so we never load the 15+ GB source into memory.
CHUNK_SIZE = 300_000

# NYC Open Data timestamps use month/day/year plus AM/PM.
# Supplying the format avoids slow and inconsistent automatic date parsing.
NYC_DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"

# Keep only columns that support workforce-demand forecasting:
# arrival time, service category, status, channel, borough, ZIP, and coordinates.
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

# Rename source columns to snake_case names so later code is shorter and less fragile.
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
''',
    ("00_extract_scope_split.ipynb", 4): r'''
# Remove previous split files so rerunning the notebook produces a clean result.
# This avoids accidentally appending a second copy of the same rows.
for path in SPLIT_DIR.glob("*.csv"):
    path.unlink()

# Track row counts and date boundaries for each split.
# This audit is important because chronological splitting is part of leakage control.
split_audit = {
    name: {"rows": 0, "min_created": None, "max_created": None}
    for name in ["train", "validation", "holdout"]
}
headers = {name: True for name in split_audit}
source_rows = 0
window_rows = 0

# Stream the raw file in chunks. Each chunk is filtered to the analysis window,
# then assigned to train/validation/holdout based only on created_date.
for chunk_number, chunk in enumerate(
    pd.read_csv(SOURCE_FILE, usecols=USE_COLUMNS, chunksize=CHUNK_SIZE, low_memory=False),
    start=1,
):
    source_rows += len(chunk)
    chunk = chunk.rename(columns=RENAME_COLUMNS)

    # Parse created_date first because it determines whether a row belongs to this project.
    created = pd.to_datetime(chunk["created_date"], format=NYC_DATE_FORMAT, errors="coerce")
    window_mask = created.between(ANALYSIS_START, ANALYSIS_END, inclusive="both")
    selected = chunk.loc[window_mask].copy()
    if selected.empty:
        if chunk_number % 25 == 0:
            print(f"Scanned chunk {chunk_number:,}; selected {window_rows:,} rows so far.")
        continue

    # Parse timestamps only for selected rows to save time.
    selected["created_date"] = pd.to_datetime(selected["created_date"], format=NYC_DATE_FORMAT, errors="coerce")
    selected["closed_date"] = pd.to_datetime(selected["closed_date"], format=NYC_DATE_FORMAT, errors="coerce")
    window_rows += len(selected)

    # Chronological split:
    # - Train supports model fitting and EDA.
    # - Validation supports model selection.
    # - Holdout is reserved for the final, once-only evaluation later.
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

        # Append each split to disk chunk by chunk.
        # Header is written only once per split file.
        output = SPLIT_DIR / f"{split}.csv"
        part.to_csv(output, mode="a", header=headers[split], index=False)
        headers[split] = False

        # Update row-count and date-boundary audit values.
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

# Save compact extraction reports. These can be committed to Git.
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
''',
    ("00_extract_scope_split.ipynb", 5): r'''
# Boundary checks guard against accidental temporal leakage.
# If any assertion fails, the split is not safe for forecasting experiments.
assert split_audit["train"]["max_created"] <= TRAIN_END
assert split_audit["validation"]["min_created"] > TRAIN_END
assert split_audit["validation"]["max_created"] <= VALIDATION_END
assert split_audit["holdout"]["min_created"] > VALIDATION_END

print("Chronological boundaries verified. Do not inspect holdout demand distributions until final evaluation.")
''',
    ("01_data_cleaning.ipynb", 1): r'''
# Import the same lightweight stack used in notebook 00.
# This keeps early data preparation easy to run on a local machine.
from pathlib import Path

import numpy as np
import pandas as pd

# Resolve root so the notebook works from the project root or notebooks/ folder.
PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent

pd.set_option("display.max_columns", 120)
pd.set_option("display.float_format", lambda value: f"{value:,.3f}")

# Raw split files are the direct output from notebook 00.
INPUT_DIR = PROJECT_ROOT / "data" / "interim" / "nyc311_raw_split"

# Cleaned records keep request-level detail for EDA and later feature engineering.
CLEAN_DIR = PROJECT_ROOT / "data" / "interim" / "nyc311_cleaned"

# Processed hourly demand files are the modeling-ready target table.
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "nyc311_hourly_demand"

# Reports record data-quality decisions in a compact, Git-friendly form.
REPORT_DIR = PROJECT_ROOT / "reports" / "nyc311" / "data_preparation"
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
''',
    ("01_data_cleaning.ipynb", 3): r'''
# Limit the first model to the five official NYC boroughs.
# Rows outside these boroughs do not support clean borough-level staffing analysis.
VALID_BOROUGHS = ["BRONX", "BROOKLYN", "MANHATTAN", "QUEENS", "STATEN ISLAND"]


def clean_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean one chronological split and return the cleaned rows plus an audit."""

    input_rows = len(frame)
    result = frame.copy()

    # Parse timestamps. created_date is required because it defines demand arrival.
    result["created_date"] = pd.to_datetime(result["created_date"], errors="coerce")
    result["closed_date"] = pd.to_datetime(result["closed_date"], errors="coerce")
    invalid_created = result["created_date"].isna()
    result = result.loc[~invalid_created].copy()

    # One unique_key should represent one service request.
    duplicate_rows = result.duplicated("unique_key").sum()
    result = result.drop_duplicates("unique_key").copy()

    # Standardize categorical fields before grouping.
    # UNKNOWN is explicit and easier to audit than blank/null categories.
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

    # Keep only boroughs that map cleanly to the workforce-demand unit.
    result["borough"] = result["borough"].str.upper()
    invalid_borough = ~result["borough"].isin(VALID_BOROUGHS)
    result = result.loc[~invalid_borough].copy()

    # Normalize ZIP to a five-digit text field.
    # It stays text because ZIP codes are identifiers, not numeric quantities.
    result["incident_zip"] = (
        result["incident_zip"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.extract(r"(\d{5})", expand=False)
        .fillna("UNKNOWN")
    )

    # Coordinates are useful for later spatial EDA, but not required for borough-level demand.
    result["latitude"] = pd.to_numeric(result["latitude"], errors="coerce")
    result["longitude"] = pd.to_numeric(result["longitude"], errors="coerce")
    result["has_valid_location"] = result["latitude"].between(40, 42) & result["longitude"].between(-75, -72)

    # Create demand-time features that will also be useful for forecasting.
    result["created_hour"] = result["created_date"].dt.floor("h")
    result["created_day"] = result["created_date"].dt.floor("D")
    result["hour"] = result["created_date"].dt.hour
    result["day_of_week"] = result["created_date"].dt.day_name()
    result["day_of_week_num"] = result["created_date"].dt.dayofweek
    result["month"] = result["created_date"].dt.month
    result["is_weekend"] = result["day_of_week_num"].ge(5).astype(int)

    # Resolution time is not call handle time, but it is useful as a workload/complexity proxy.
    resolution = (result["closed_date"] - result["created_date"]).dt.total_seconds() / 3600
    result["resolution_hours"] = resolution.where(resolution.ge(0))

    # Return an audit so cleaning decisions remain visible.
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
    """Aggregate request records into the model target: hourly demand by borough."""

    # request_count is created here by counting service-request rows.
    # This is the future target for workforce demand forecasting.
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

    # Build a complete hour x borough grid so missing combinations become zero demand.
    # This prevents the model from confusing missing rows with missing data.
    hours = pd.date_range(grouped["created_hour"].min(), grouped["created_hour"].max(), freq="h")
    index = pd.MultiIndex.from_product([hours, VALID_BOROUGHS], names=["created_hour", "borough"])
    complete = grouped.set_index(["created_hour", "borough"]).reindex(index).reset_index()

    for column in ["request_count", "phone_requests", "online_requests", "mobile_requests"]:
        complete[column] = complete[column].fillna(0).astype(int)

    complete["median_resolution_hours"] = complete["median_resolution_hours"].fillna(0)

    # Add time features to the aggregated table, matching the future modeling unit.
    complete["hour"] = complete["created_hour"].dt.hour
    complete["day_of_week"] = complete["created_hour"].dt.day_name()
    complete["day_of_week_num"] = complete["created_hour"].dt.dayofweek
    complete["month"] = complete["created_hour"].dt.month
    complete["is_weekend"] = complete["day_of_week_num"].ge(5).astype(int)
    return complete
''',
    ("01_data_cleaning.ipynb", 4): r'''
# Clean each chronological split using the same deterministic policy.
# The holdout is cleaned structurally, but we still avoid using it for EDA or model selection.
audits = []
cleaned_parts = []

for split in ["train", "validation", "holdout"]:
    frame = pd.read_csv(INPUT_DIR / f"{split}.csv", low_memory=False)
    cleaned, audit = clean_split(frame)
    audit["split"] = split
    audits.append(audit)

    # Save request-level cleaned rows for EDA and later feature work.
    cleaned.to_csv(CLEAN_DIR / f"{split}.csv", index=False)

    # Save model-ready hourly demand rows for forecasting notebooks.
    hourly = hourly_grid(cleaned)
    hourly.to_csv(PROCESSED_DIR / f"{split}.csv", index=False)

    cleaned_parts.append(cleaned.assign(split=split))
    print(f"{split}: {len(frame):,} raw rows -> {len(cleaned):,} cleaned rows -> {len(hourly):,} hourly borough rows")

# Save the cleaning audit as a durable report.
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
''',
    ("01_data_cleaning.ipynb", 5): r'''
# Profile the training split after cleaning.
# We use training only because validation/holdout should not influence data decisions.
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
''',
}


EDA_CELL_COMMENTS = {
    1: """# Load the cleaned request-level training data and the processed hourly demand table.
# This notebook intentionally uses only the training split for EDA, so validation and holdout
# remain independent for model selection and final evaluation.
# The cleaned file supports request/category/channel/location summaries.
# The hourly file supports workforce-demand profiles by hour and borough.
""",
    2: """# Summarize total request demand by borough.
# This tells a workforce planning audience where the largest service volume occurs.
# valid_location_rate checks whether the geography is reliable enough for later spatial EDA.
# median_resolution_hours is a rough workload/complexity signal, not true call handle time.
""",
    3: """# Summarize demand by intake channel.
# For Chase-style workforce planning, channel mix matters because phone, online,
# mobile, branch, and back-office work can require different staffing pools.
# Here NYC311 channels act as a public-data proxy for contact-channel demand.
""",
    4: """# Identify the highest-volume service problems in the training split.
# These categories are similar to Chase request types such as disputes, card issues,
# account service, fraud cases, or branch appointments.
# The output helps decide whether later models should forecast total demand only
# or also model category-specific workload.
""",
    5: """# Build hourly demand profiles by weekday and hour.
# Workforce planners need this pattern because staffing requirements usually vary
# within the day, not only by total daily volume.
# mean_requests captures expected demand; p90_requests captures peak-risk demand.
""",
    6: """# Build daily borough-level demand and a heatmap-ready matrix.
# Daily demand is useful for trend and seasonality review.
# The heatmap matrix supports quick visual inspection of when and where demand peaks.
""",
    7: """# Write lightweight SVG figures without requiring matplotlib.
# These figures are small enough for Git and can be embedded in the README later.
# The bar chart communicates borough demand concentration.
# The line chart communicates the average citywide intraday demand pattern.
""",
}


def annotate_standard_cell(notebook_name: str, cell_index: int, source: str) -> str:
    """Add explanatory comments to generated cells not fully replaced above."""
    stripped = source.strip()
    if not stripped:
        return source
    if notebook_name == "02_detailed_eda.ipynb" and cell_index in EDA_CELL_COMMENTS:
        generic_prefix = (
            "# This cell creates a compact EDA report from the training split only.\n"
            "# Outputs are saved under reports/nyc311/eda so the project can be reviewed without rerunning everything.\n"
        )
        if source.startswith(generic_prefix):
            source = source[len(generic_prefix) :]
        return EDA_CELL_COMMENTS[cell_index] + source
    if stripped.startswith("#"):
        return source
    return (
        "# This cell performs one reproducible project step and writes compact outputs when needed.\n"
        "# Comments explain both the code mechanics and the workforce-forecasting reason for the step.\n"
        + source
    )


def main() -> None:
    for notebook_path in sorted(NOTEBOOK_DIR.glob("*.ipynb")):
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") != "code":
                continue
            key = (notebook_path.name, index)
            if key in ANNOTATED_SOURCES:
                source = ANNOTATED_SOURCES[key].strip() + "\n"
            else:
                source = annotate_standard_cell(
                    notebook_path.name, index, "".join(cell.get("source", []))
                )
            cell["source"] = source.splitlines(keepends=True)
        notebook_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
        print(f"Annotated {notebook_path}")


if __name__ == "__main__":
    main()
