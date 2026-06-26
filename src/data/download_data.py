import urllib.request
import zipfile
from pathlib import Path

from src.utils.logger import logger
from src.utils.paths import DATA_RAW


def download_movielens_100k(dest: Path = DATA_RAW):
    url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
    zip_path = dest / "ml-100k.zip"
    extract_dir = dest / "ml-100k"

    if extract_dir.exists():
        logger.info("MovieLens 100K already downloaded at %s", extract_dir)
        return extract_dir

    dest.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MovieLens 100K from %s ...", url)
    urllib.request.urlretrieve(url, zip_path)
    logger.info("Extracting %s ...", zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)

    zip_path.unlink()
    logger.info("Dataset ready at %s", extract_dir)
    return extract_dir


if __name__ == "__main__":
    download_movielens_100k()
