import zipfile
from pathlib import Path

import requests

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
RAW_DIR = Path("data/raw")
ZIP_PATH = RAW_DIR / "ml-1m.zip"

RAW_DIR.mkdir(parents=True, exist_ok=True)

if not (RAW_DIR / "ml-1m").exists():
    print("Téléchargement en cours...")
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    ZIP_PATH.write_bytes(response.content)

    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(RAW_DIR)
    print("Dataset téléchargé et décompressé dans data/raw/ml-1m")
else:
    print("Dataset déjà présent.")