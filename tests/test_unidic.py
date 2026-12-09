import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import filelock
import pytest

from g2pflow import G2PPipelineConfig, build_pipeline_from_config
from g2pflow.converters._unidic import resolve_unidic


FILES = ("sys.dic", "unk.dic", "matrix.bin", "char.bin", "dicrc")
DEFAULT_URL = "https://clrd.ninjal.ac.jp/unidic_archive/2512/unidic-cwj-202512.zip"
OLDER_URL = "https://clrd.ninjal.ac.jp/unidic_archive/2302/unidic-cwj-202302.zip"


def archive_bytes(files=(*FILES, "COPYING"), prefix="unidic-cwj/"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for filename in files:
            archive.writestr(prefix + filename, filename)
    return buffer.getvalue()


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("G2PFLOW_CACHE_DIR", str(tmp_path / "cache with spaces"))
    calls = []

    def open_url(url, timeout):
        calls.append(url)
        response = io.BytesIO(archive_bytes(prefix="" if url == OLDER_URL else "unidic-cwj/"))
        response.headers = {"Content-Length": str(len(response.getvalue()))}
        return response

    monkeypatch.setattr("urllib.request.urlopen", open_url)
    return calls


def test_default_and_selected_versions_are_cached_separately(downloads):
    latest = resolve_unidic()
    previous = resolve_unidic(unidic_version="2023.02")
    assert latest != previous
    assert latest.name == "2025.12"
    assert previous.name == "2023.02"
    assert downloads == [DEFAULT_URL, OLDER_URL]
    for path in (latest, previous):
        assert (path / "sys.dic").read_bytes() == b"sys.dic"
        assert (path / "COPYING").read_bytes() == b"COPYING"
    assert resolve_unidic() == latest
    assert resolve_unidic(unidic_version="2023.02") == previous
    assert downloads == [DEFAULT_URL, OLDER_URL]


def test_unsupported_version_and_explicit_path(downloads, tmp_path):
    with pytest.raises(ValueError, match="Unsupported UniDic version"):
        resolve_unidic(unidic_version="unknown")
    explicit = tmp_path / "explicit"
    explicit.mkdir()
    assert resolve_unidic(explicit, "unknown") == explicit
    with pytest.raises(FileNotFoundError, match="UniDic dictionary does not exist"):
        resolve_unidic(tmp_path / "missing")
    assert not downloads


def test_incomplete_cache_is_repaired(downloads):
    path = resolve_unidic()
    (path / "matrix.bin").unlink()
    assert resolve_unidic() == path
    assert (path / "matrix.bin").read_bytes() == b"matrix.bin"
    assert downloads == [DEFAULT_URL, DEFAULT_URL]


def test_invalid_archive_does_not_publish_dictionary(downloads, monkeypatch, tmp_path):
    def incomplete(url, timeout):
        response = io.BytesIO(archive_bytes(("sys.dic",)))
        response.headers = {}
        return response

    with monkeypatch.context() as patch:
        patch.setattr("urllib.request.urlopen", incomplete)
        with pytest.raises(ValueError, match="complete UniDic dictionary"):
            resolve_unidic()
    assert not (tmp_path / "cache with spaces" / "unidic" / "2025.12").exists()
    assert (resolve_unidic() / "matrix.bin").is_file()
    assert downloads == [DEFAULT_URL]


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
        first = pool.submit(resolve_unidic)
        try:
            assert entered.wait(10)
            second = pool.submit(resolve_unidic)
            assert second_attempt.wait(10)
        finally:
            release.set()
        assert first.result(timeout=10) == second.result(timeout=10)
    assert downloads == [DEFAULT_URL]


@pytest.mark.parametrize("version,url", [(None, DEFAULT_URL), ("2023.02", OLDER_URL)])
def test_pipeline_backends_share_selected_dictionary(downloads, kana_dict, monkeypatch, version, url):
    import fugashi

    paths = []

    class Tagger:
        def __init__(self, options):
            path = options.split('-d "')[1].rstrip('"')
            dictionary = Path(path)
            assert (dictionary / "sys.dic").is_file()
            paths.append(dictionary)
            self.node = SimpleNamespace(surface="猫", feature=SimpleNamespace(pron="ネコ"))

        def __call__(self, text):
            return [self.node]

        def nbestToNodeList(self, text, nbest):
            return [[self.node]]

    monkeypatch.setattr(fugashi, "Tagger", Tagger)
    options = {"unidic_version": version} if version is not None else {}
    for identifier in ("japanese-mecab", "japanese-kashi"):
        config = G2PPipelineConfig.model_validate({"converters": [{
            "id": identifier, "kwargs": {
                "dict_path": str(kana_dict), **options,
            },
        }]})
        pipeline = build_pipeline_from_config(config)
        words = (pipeline.convert("猫", languages=["ja"]) if identifier == "japanese-mecab"
                 else pipeline.convert_pfml('<word language="ja">猫</word>'))
        word, = words
        assert [group.script for group in word.readings[0].paths[0]] == ["ne", "ko"]
    assert paths[0] == paths[1]
    assert paths[0].name == (version or "2025.12")
    assert downloads == [url]
