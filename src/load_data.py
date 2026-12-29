import json
from pathlib import Path

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_PATH = ROOT / "data" / "processed" / "cheat_10k.csv"
DATA_URL = "https://raw.githubusercontent.com/botianzhe/CHEAT/main/data"

DATA_FILES = (
    ("ieee-init.jsonl", "human", 0),
    ("ieee-generation.jsonl", "generation", 1),
    ("ieee-polish.jsonl", "polish", 1),
    ("ieee-fusion.jsonl", "fusion", 1),
)
UPSTREAM_FILENAMES = {
    "ieee-generation.jsonl": "ieee-chatgpt-generation.jsonl",
    "ieee-polish.jsonl": "ieee-chatgpt-polish.jsonl",
    "ieee-fusion.jsonl": "ieee-chatgpt-fusion.jsonl",
}
SUBSET_SIZES = {
    "human": 5_000,
    "generation": 1_667,
    "polish": 1_667,
    "fusion": 1_666,
}
TEXT_FIELD_NAMES = {"abstract", "text"}


def download_if_missing(filename):
    destination = RAW_DIR / filename
    if destination.exists():
        return destination

    source_filename = UPSTREAM_FILENAMES.get(filename, filename)
    url = f"{DATA_URL}/{source_filename}"
    temporary_path = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with requests.get(url, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            with temporary_path.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
        temporary_path.replace(destination)
    except requests.RequestException as exc:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {filename} from {url}: {exc}") from exc
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination


def parse_json_object(line, path, line_number):
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path.name} at line {line_number}: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON object in {path.name} at line {line_number}.")
    return record


def inspect_text_field(path):
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            first_record = parse_json_object(line, path, line_number)
            recognized = [
                key for key in first_record
                if isinstance(key, str) and key.casefold() in TEXT_FIELD_NAMES
            ]
            if not recognized:
                keys = ", ".join(map(str, first_record.keys())) or "(none)"
                raise ValueError(
                    f"No abstract/text field found in the first JSON object of "
                    f"{path.name}; available keys: {keys}."
                )
            return recognized[0]
    raise ValueError(f"{path.name} contains no JSON records.")


def read_dataset(path, subset, label):
    preferred_field = inspect_text_field(path)
    rows = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = parse_json_object(line, path, line_number)
            value = record.get(preferred_field)
            if not isinstance(value, str) or not value.strip():
                value = next(
                    (
                        item for key, item in record.items()
                        if isinstance(key, str)
                        and key.casefold() in TEXT_FIELD_NAMES
                        and isinstance(item, str)
                        and item.strip()
                    ),
                    None,
                )
            if value is None or not value.strip():
                continue
            rows.append({"text": value, "label": label, "subset": subset})
    return rows


def build_dataset():
    rows = []
    for filename, subset, label in DATA_FILES:
        path = download_if_missing(filename)
        rows.extend(read_dataset(path, subset, label))

    if not rows:
        raise ValueError("No non-empty abstract text was found in the source files.")

    combined = pd.DataFrame(rows, columns=["text", "label", "subset"])
    combined = combined.drop_duplicates(subset=["text"], keep="first")

    available = combined["subset"].value_counts().to_dict()
    insufficient = {
        subset: (available.get(subset, 0), required)
        for subset, required in SUBSET_SIZES.items()
        if available.get(subset, 0) < required
    }
    if insufficient:
        details = ", ".join(
            f"{subset}: found {found}, need {required}"
            for subset, (found, required) in insufficient.items()
        )
        raise ValueError(
            f"Not enough unique non-empty rows for the 10,000-row sample: {details}."
        )

    sampled = pd.concat(
        [
            combined.loc[combined["subset"] == subset].sample(
                n=count, random_state=42
            )
            for subset, count in SUBSET_SIZES.items()
        ],
        ignore_index=True,
    ).loc[:, ["text", "label", "subset"]]
    return sampled


def verify_output(path):
    result = pd.read_csv(path)
    label_distribution = result["label"].value_counts().sort_index().to_dict()
    subset_distribution = result["subset"].value_counts().to_dict()
    null_count = int(result.isna().sum().sum())
    expected_labels = {0: 5_000, 1: 5_000}

    errors = []
    if list(result.columns) != ["text", "label", "subset"]:
        errors.append(f"unexpected columns: {list(result.columns)}")
    if result.shape != (10_000, 3):
        errors.append(f"unexpected shape: {result.shape}")
    if null_count:
        errors.append(f"found {null_count} null values")
    if label_distribution != expected_labels:
        errors.append(f"unexpected label distribution: {label_distribution}")
    if subset_distribution != SUBSET_SIZES:
        errors.append(f"unexpected subset distribution: {subset_distribution}")
    if result["text"].duplicated().any():
        errors.append("duplicate text rows found in output")

    print(f"Final shape: {result.shape}")
    print(f"Null count: {null_count}")
    print(f"Label distribution: {label_distribution}")
    print(f"Subset distribution: {subset_distribution}")
    if errors:
        print(f"Errors: {len(errors)}")
        raise ValueError("Output verification failed: " + "; ".join(errors))
    print("Errors: 0")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset()
    dataset.to_csv(OUTPUT_PATH, index=False)
    verify_output(OUTPUT_PATH)


if __name__ == "__main__":
    main()
