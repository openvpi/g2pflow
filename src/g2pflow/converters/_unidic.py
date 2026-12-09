"""Resolve and install official UniDic CWJ dictionaries for Japanese backends."""

import os
import shutil
import tempfile
import zipfile
from pathlib import Path

from ._resources import default_cache_dir, _download

DEFAULT_UNIDIC_VERSION = "2025.12"
_ARCHIVE_BASE = "https://clrd.ninjal.ac.jp/unidic_archive"
_ARCHIVES = {
    "2025.12": "2512/unidic-cwj-202512.zip",
    "2023.02": "2302/unidic-cwj-202302.zip",
    "3.1.1": "cwj/3.1.1/unidic-cwj-3.1.1.zip",
    "3.1.0": "cwj/3.1.0/unidic-cwj-3.1.0.zip",
}
_REQUIRED_FILES = ("sys.dic", "unk.dic", "matrix.bin", "char.bin", "dicrc")


def _is_dictionary(path: Path) -> bool:
    return all((path / name).is_file() for name in _REQUIRED_FILES)


def resolve_unidic(
    unidic_dir: str | Path | None = None,
    unidic_version: str = DEFAULT_UNIDIC_VERSION,
) -> Path:
    """Return an explicit directory or install the selected CWJ analysis archive."""
    if unidic_dir is not None:
        path = Path(unidic_dir).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"UniDic dictionary does not exist: {path}")
        return path

    if unidic_version not in _ARCHIVES:
        raise ValueError(
            f"Unsupported UniDic version {unidic_version!r}; "
            f"choose from {', '.join(_ARCHIVES)} or supply unidic_dir."
        )
    target = (default_cache_dir() / "unidic" / unidic_version).resolve()
    if _is_dictionary(target):
        return target

    from filelock import FileLock

    target.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete dictionaries, and serialize downloads per version.
    with FileLock(str(target.parent / f"{target.name}.download.lock")):
        if _is_dictionary(target):
            return target
        url = f"{_ARCHIVE_BASE}/{_ARCHIVES[unidic_version]}"
        print(f"[g2pflow] downloading {url} ...", flush=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            stage = Path(directory)
            archive = stage / "unidic.zip"
            _download(url, archive)
            extracted = stage / "extracted"
            with zipfile.ZipFile(archive) as source:
                source.extractall(extracted)
            dictionaries = [
                path.parent for path in extracted.rglob("sys.dic")
                if _is_dictionary(path.parent)
            ]
            if len(dictionaries) != 1:
                raise ValueError(f"Expected one complete UniDic dictionary in {url}")
            if target.exists():
                shutil.rmtree(target)
            dictionaries[0].replace(target)
    return target


def create_tagger(
    unidic_dir: str | Path | None = None,
    unidic_version: str = DEFAULT_UNIDIC_VERSION,
):
    import fugashi

    dicdir = resolve_unidic(unidic_dir, unidic_version)
    rc = dicdir / "mecabrc"
    rc_path = rc if rc.is_file() else Path(os.devnull)
    # Explicit paths avoid system dictionaries and support spaces in paths.
    return fugashi.Tagger(f'-r "{rc_path.as_posix()}" -d "{dicdir.as_posix()}"')
