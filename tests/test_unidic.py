import io
import shlex
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import filelock
import pytest

from g2pflow import G2PPipelineConfig, build_pipeline_from_config
from g2pflow.converters import _unidic


def archive_bytes(pronunciation="ネコ", *, prefix="dictionary/", complete=True):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(prefix + "sys.dic", pronunciation)
        if complete:
            for name in ("unk.dic", "matrix.bin", "char.bin", "dicrc", "COPYING"):
                archive.writestr(prefix + name, name)
    return buffer.getvalue()


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("G2PFLOW_CACHE_DIR", str(tmp_path / "cache with spaces"))
    monkeypatch.setattr(_unidic, "DEFAULT_UNIDIC_VERSION", "primary")
    monkeypatch.setattr(_unidic, "_ARCHIVES", {
        "primary": "https://example.invalid/primary.zip",
        "alternative": "https://example.invalid/alternative.zip",
    })
    archives = {
        "https://example.invalid/primary.zip": archive_bytes(),
        "https://example.invalid/alternative.zip": archive_bytes("ネカ", prefix=""),
    }
    fetched = Counter()

    def open_url(url, timeout):
        if url not in archives:
            raise OSError("download unavailable")
        data = archives[url]
        fetched[url] += 1
        response = io.BytesIO(data)
        response.headers = {"Content-Length": str(len(data))}
        return response

    monkeypatch.setattr("urllib.request.urlopen", open_url)
    return SimpleNamespace(archives=archives, fetched=fetched)


def test_default_and_selected_versions_are_cached_separately(downloads):
    default = _unidic.resolve_unidic()
    alternative = _unidic.resolve_unidic(unidic_version="alternative")
    assert (default / "sys.dic").read_text(encoding="utf-8") == "ネコ"
    assert (alternative / "sys.dic").read_text(encoding="utf-8") == "ネカ"
    assert (default / "COPYING").read_bytes() == b"COPYING"

    # Cached versions must remain available when the network is unavailable.
    downloads.archives.clear()
    assert _unidic.resolve_unidic() == default
    assert _unidic.resolve_unidic(unidic_version="alternative") == alternative


def test_unsupported_version_and_explicit_path(downloads, tmp_path):
    with pytest.raises(ValueError, match="Unsupported UniDic version"):
        _unidic.resolve_unidic(unidic_version="unknown")
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    assert _unidic.resolve_unidic(explicit, "unknown") == explicit.resolve()
    with pytest.raises(FileNotFoundError):
        _unidic.resolve_unidic(tmp_path / "missing")
    assert not downloads.fetched


def test_incomplete_cache_is_repaired(downloads):
    path = _unidic.resolve_unidic()
    (path / "matrix.bin").unlink()
    assert (_unidic.resolve_unidic() / "matrix.bin").read_bytes() == b"matrix.bin"


def test_incomplete_archive_can_be_retried(downloads):
    url = "https://example.invalid/primary.zip"
    valid = downloads.archives[url]
    downloads.archives[url] = archive_bytes(complete=False)
    with pytest.raises(ValueError):
        _unidic.resolve_unidic()
    downloads.archives[url] = valid
    assert (_unidic.resolve_unidic() / "matrix.bin").is_file()
    assert downloads.fetched[url] == 2


def test_failed_download_can_be_retried(downloads):
    url = "https://example.invalid/primary.zip"
    archive = downloads.archives.pop(url)
    with pytest.raises(OSError):
        _unidic.resolve_unidic()
    downloads.archives[url] = archive
    assert (_unidic.resolve_unidic() / "sys.dic").read_text(encoding="utf-8") == "ネコ"


def test_concurrent_first_use_downloads_once(downloads, monkeypatch):
    real_lock = filelock.FileLock
    real_urlopen = urllib.request.urlopen
    entered, second_attempt, release = Event(), Event(), Event()

    class ObservedLock:
        def __init__(self, path):
            self.lock = real_lock(path)

        def __enter__(self):
            if entered.is_set():
                second_attempt.set()
            return self.lock.__enter__()

        def __exit__(self, *args):
            return self.lock.__exit__(*args)

    def open_url(url, timeout):
        entered.set()
        assert release.wait(10)
        return real_urlopen(url, timeout)

    monkeypatch.setattr(filelock, "FileLock", ObservedLock)
    monkeypatch.setattr("urllib.request.urlopen", open_url)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_unidic.resolve_unidic)
        try:
            assert entered.wait(10)
            second = pool.submit(_unidic.resolve_unidic)
            assert second_attempt.wait(10)
        finally:
            release.set()
        for future in (first, second):
            assert (future.result(timeout=10) / "sys.dic").read_text(encoding="utf-8") == "ネコ"
    assert sum(downloads.fetched.values()) == 1


@pytest.fixture
def native_backend(monkeypatch):
    import fugashi

    class Tagger:
        def __init__(self, options):
            args = shlex.split(options)
            dictionary = Path(args[args.index("-d") + 1])
            self.pronunciation = (dictionary / "sys.dic").read_text(encoding="utf-8")

        def __call__(self, text):
            return [SimpleNamespace(surface=text, feature=SimpleNamespace(pron=self.pronunciation))]

        def nbestToNodeList(self, text, nbest):
            return [self(text)]

    monkeypatch.setattr(fugashi, "Tagger", Tagger)


def test_pipeline_backends_use_managed_dictionary(downloads, dictionary, native_backend):
    mapping = dictionary("ne\tNE\nko\tKO\nka\tKA\n")
    for identifier in ("japanese-mecab", "japanese-kashi"):
        for options, expected in (({}, ["ne", "ko"]),
                                  ({"unidic_version": "alternative"}, ["ne", "ka"])):
            config = G2PPipelineConfig.model_validate({"converters": [{
                "id": identifier, "kwargs": {"dict_path": str(mapping), **options},
            }]})
            pipeline = build_pipeline_from_config(config)
            words = (pipeline.convert("猫", languages=["ja"]) if identifier == "japanese-mecab"
                     else pipeline.convert_pfml('<word language="ja">猫</word>'))
            word, = words
            assert [group.script for group in word.readings[0].paths[0]] == expected
        # Kashi must be able to reuse the dictionaries fetched by MeCab.
        if identifier == "japanese-mecab":
            downloads.archives.clear()


def test_pipeline_uses_explicit_dictionary(downloads, dictionary, native_backend, tmp_path):
    explicit = tmp_path / "external dictionary"
    with zipfile.ZipFile(io.BytesIO(archive_bytes(prefix=""))) as archive:
        archive.extractall(explicit)
    mapping = dictionary("ne\tNE\nko\tKO\n")
    config = G2PPipelineConfig.model_validate({"converters": [{
        "id": "japanese-mecab", "kwargs": {
            "dict_path": str(mapping), "unidic_dir": str(explicit),
            "unidic_version": "alternative",
        },
    }]})
    word, = build_pipeline_from_config(config).convert("猫", languages=["ja"])
    assert [group.script for group in word.readings[0].paths[0]] == ["ne", "ko"]
    assert not downloads.fetched
