from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


def save_uploaded_files(uploaded_files):
    saved_files = []

    for file in uploaded_files:
        file_path = RAW_DATA_DIR / Path(file.name).name

        with open(file_path, "wb") as f:
            f.write(file.getbuffer())

        saved_files.append(str(file_path))

    return saved_files


def get_available_datasets():
    return sorted(RAW_DATA_DIR.glob("*.csv"))


def load_dataset(dataset_name):
    file_path = RAW_DATA_DIR / Path(dataset_name).name

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_name}"
        )

    return pd.read_csv(file_path)