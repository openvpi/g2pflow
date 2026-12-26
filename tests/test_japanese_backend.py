import builtins
import pickle
import sys
from types import ModuleType, SimpleNamespace

import pytest

from g2pflow import G2PConversionError, G2PGroup, G2PPipeline
from g2pflow.converters.japanese import JapaneseKashiConverter, JapaneseMecabConverter
from g2pflow.preprocessors.simple import NormalizeUnicodePreprocessor


def node(surface, pron):
    return SimpleNamespace(surface=surface, feature=SimpleNamespace(pron=pron))


class TaggerDouble:
    def __init__(self, surfaces, analyses):
        self.surfaces = surfaces
        self.analyses = analyses

    def __call__(self, text):
        return [node(surface, None) for surface in self.surfaces]

    def nbestToNodeList(self, surface, nbest):
        return self.analyses.get(surface, [])[:nbest]


@pytest.fixture
def backend(monkeypatch, tmp_path):
    dicdir = tmp_path / "Uni Dic" / "dicdir"
    dicdir.mkdir(parents=True)
    events = []
    native = TaggerDouble([], {})
    fugashi = ModuleType("fugashi")

    def tagger(options):
        events.append(("tagger", options))
        return native

    fugashi.Tagger = tagger
    monkeypatch.setitem(sys.modules, "fugashi", fugashi)
    return SimpleNamespace(dicdir=dicdir, events=events, native=native, fugashi=fugashi)


def test_construction_does_not_initialize_or_download(kana_dict, backend, monkeypatch):
    monkeypatch.setenv("G2PFLOW_CACHE_DIR", str(backend.dicdir.parent / "cache"))

    def unexpected_download(*args, **kwargs):
        pytest.fail("Construction and empty conversion must not download resources")

    monkeypatch.setattr("urllib.request.urlopen", unexpected_download)
    instance = JapaneseMecabConverter(str(kana_dict))
    assert backend.events == []
    assert instance.find("word猫かなabc") == (4, 7)
    assert instance.find("romaji") is None
    assert instance.convert("") == []
    assert backend.events == []


def test_tagger_failure_propagates(kana_dict, backend, monkeypatch):
    def broken(options):
        raise RuntimeError("invalid dictionary")

    monkeypatch.setattr(backend.fugashi, "Tagger", broken)
    with pytest.raises(RuntimeError, match="invalid dictionary"):
        JapaneseMecabConverter(str(kana_dict), unidic_dir=str(backend.dicdir)).convert("猫")


def test_transitive_missing_dependency_is_not_hidden(kana_dict, monkeypatch):
    original = builtins.__import__

    def broken(name, *args, **kwargs):
        if name == "fugashi":
            raise ModuleNotFoundError("internal backend dependency", name="internal_dependency")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken)
    with pytest.raises(ModuleNotFoundError) as exc:
        JapaneseMecabConverter(str(kana_dict))._get_tagger()
    assert exc.value.name == "internal_dependency"


def test_nbest_keeps_whole_word_unique_readings_and_groups(kana_dict):
    instance = JapaneseMecabConverter(str(kana_dict))
    instance._tagger = TaggerDouble(["猫"], {"猫": [
        [node("猫", "ネコ")], [node("猫", "ネコ")],
        [node("猫", "ネカ")], [node("猫", "*")], [node("猫", "-")],
        [node("猫", "")], [node("別", "ネコ")],
        [node("猫", "ネ"), node("猫", "コ")],
    ]})
    word = instance.convert("猫")[0]
    assert word.text == "猫"
    assert [[group.script for group in reading.paths[0]] for reading in word.readings] == [
        ["ne", "ko"], ["ne", "ka"],
    ]


def test_reading_combines_dictionary_paths_without_crossing_readings(dictionary):
    path = dictionary("ne\tn e\nne\tN E\nko\tk o\nko\tK O\n")
    instance = JapaneseMecabConverter(str(path))
    instance._tagger = TaggerDouble(["猫"], {"猫": [[node("猫", "ネコ")]]})
    paths = instance.convert("猫")[0].readings[0].paths
    assert [[group.phonemes for group in candidate] for candidate in paths] == [
        [["n", "e"], ["k", "o"]], [["n", "e"], ["K", "O"]],
        [["N", "E"], ["k", "o"]], [["N", "E"], ["K", "O"]],
    ]


def test_kana_fallback_and_split_digraph(kana_dict):
    instance = JapaneseMecabConverter(str(kana_dict))
    instance._tagger = TaggerDouble(["き", "ゃ", "ー"], {})
    words = instance.convert("きゃー")
    assert [word.text for word in words] == ["きゃ"]
    assert words[0].readings[0].paths[0][0].phonemes == ["ky", "a"]


def test_silent_mecab_readings_do_not_appear_in_results(kana_dict):
    instance = JapaneseMecabConverter(str(kana_dict))
    instance._tagger = TaggerDouble(["ー"], {"ー": [[node("ー", "ー")]]})
    assert instance.convert("ー") == []
    assert instance.convert_word("ー") is None


def test_missing_non_kana_reading_raises(kana_dict):
    instance = JapaneseMecabConverter(str(kana_dict))
    instance._tagger = TaggerDouble(["猫"], {})
    with pytest.raises(G2PConversionError) as exc:
        instance.convert("猫")
    assert exc.value.unconverted_tokens == ["猫"]


def test_pickled_mecab_reinitializes_the_tagger(dictionary, backend):
    path = dictionary("kka\tCLOSURE K A\n")
    instance = JapaneseMecabConverter(
        str(path), double_written_sokuon=True, unidic_dir=str(backend.dicdir),
    )
    backend.native.surfaces = ["っ", "か"]
    backend.native.handle = lambda: None
    words = instance.convert("っか")
    restored = pickle.loads(pickle.dumps(instance))
    assert restored.convert("っか") == words
    assert len(backend.events) == 2


@pytest.mark.parametrize("converter", [JapaneseMecabConverter, JapaneseKashiConverter])
@pytest.mark.parametrize("nbest", [1, 2])
def test_whole_word_sokuon_preserves_dictionary_paths_per_reading(
    dictionary, backend, converter, nbest,
):
    path = dictionary("ta\tT A\ntta\tCLOSURE T A\ntta\tGEM_T A\nkka\tGEM_K A\n")
    instance = converter(
        str(path), unidic_dir=str(backend.dicdir), nbest=nbest, double_written_sokuon=True,
    )
    backend.native.analyses["word"] = [
        [node("word", "タッタ")], [node("word", "タッカ")],
    ]
    word = instance.convert_word("word")
    assert [[[(group.script, group.phonemes) for group in path] for path in reading.paths]
            for reading in word.readings] == [
        [[("ta", ["T", "A"]), ("tta", ["CLOSURE", "T", "A"])],
         [("ta", ["T", "A"]), ("tta", ["GEM_T", "A"])]],
        [[("ta", ["T", "A"]), ("kka", ["GEM_K", "A"])]],
    ][:nbest]


@pytest.mark.parametrize("converter", [JapaneseMecabConverter, JapaneseKashiConverter])
def test_whole_word_skips_unsupported_sokuon_readings(dictionary, backend, converter):
    path = dictionary("ni\tNI\ncl\tCL\npo\tPO\nho\tHO\nn\tN\n")
    instance = converter(str(path), unidic_dir=str(backend.dicdir), double_written_sokuon=True)
    backend.native.analyses["日本"] = [[node("日本", "ニッポン")], [node("日本", "ニホン")]]
    word = instance.convert_word("日本")
    assert [[group.script for group in r.paths[0]] for r in word.readings] == [["ni", "ho", "n"]]


@pytest.mark.parametrize("converter", [JapaneseMecabConverter, JapaneseKashiConverter])
@pytest.mark.parametrize("nbest", [True, False, 0, -1, 1.5])
def test_invalid_nbest(kana_dict, converter, nbest):
    with pytest.raises(ValueError, match="positive integer"):
        converter(str(kana_dict), nbest=nbest)


def test_pfml_fixed_word_prefers_whole_word_candidates(kana_dict):
    instance = JapaneseMecabConverter(str(kana_dict))
    instance._tagger = TaggerDouble(["unwanted", "segmentation"], {"猫": [
        [node("猫", "ネコ")], [node("猫", "ネカ")],
    ]})
    word = G2PPipeline(converters=[instance]).convert_pfml('<word language="ja">猫</word>')[0]
    assert word.text == "猫"
    assert [[g.script for g in r.paths[0]] for r in word.readings] == [["ne", "ko"], ["ne", "ka"]]


def test_pfml_fixed_word_composes_independent_internal_units(kana_dict):
    instance = JapaneseMecabConverter(str(kana_dict))
    instance._tagger = TaggerDouble(["ね", "こ"], {})
    word = G2PPipeline(converters=[instance]).convert_pfml('<word language="ja">ねこ</word>')[0]
    assert word.text == "ねこ"
    assert [[g.script for g in p] for p in word.readings[0].paths] == [["ne", "ko"]]


@pytest.mark.parametrize("has_readings", [True, False])
def test_mecab_with_unicode_preprocessor(dictionary, has_readings):
    instance = JapaneseMecabConverter(str(dictionary("ga\tG A\ngya\tGY A\n")))

    class NormalizedTagger(TaggerDouble):
        def __call__(self, text):
            assert text == "がぎゃ"
            return super().__call__(text)

    analyses = ({"が": [[node("が", "ガ")]], "ぎゃ": [[node("ぎゃ", "ギャ")]]}
                if has_readings else {})
    instance._tagger = NormalizedTagger(["が", "ぎ", "ゃ"], analyses)
    pipeline = G2PPipeline(preprocessors=[NormalizeUnicodePreprocessor()], converters=[instance])
    words = pipeline.convert("か\u3099き\u3099ゃ")
    assert [word.text for word in words] == ["が", "ぎゃ"]
    assert [[g.script for g in word.readings[0].paths[0]] for word in words] == [["ga"], ["gya"]]


def test_preprocessed_mecab_fixed_word(dictionary):
    instance = JapaneseMecabConverter(str(dictionary("gya\tGY A\n")))
    instance._tagger = TaggerDouble([], {"ぎゃ": [[node("ぎゃ", "ギャ")]]})
    text = "き\u3099ゃ"
    pipeline = G2PPipeline(preprocessors=[NormalizeUnicodePreprocessor()], converters=[instance])
    word = pipeline.convert_pfml(f'<word language="ja">{text}</word>')[0]
    assert word.text == text
    assert word.readings[0].paths == [[G2PGroup("gya", ["GY", "A"])]]


def test_independent_backend_words_keep_their_boundaries(kana_dict):
    instance = JapaneseMecabConverter(str(kana_dict))
    instance._tagger = TaggerDouble(["猫", "が"], {
        "猫": [[node("猫", "ネコ")]], "が": [[node("が", "ガ")]],
    })
    assert [word.text for word in instance.convert("猫が")] == ["猫", "が"]
