"""Japanese reading backends and shared kana-to-phoneme conversion."""

import importlib.util
from abc import abstractmethod
from itertools import product
from pathlib import Path

from ..registry import converter
from ._kana import (
    SILENT_KANA, KanaReading, KanaSegment, _hiragana, parse_kana, prepare_kana_segments,
)
from ._resources import default_cache_dir
from ._unidic import create_tagger
from .base import (
    Converter, G2PConversionError, G2PGroup, G2PPath, G2PReading, G2PWord,
    compose_word,
)
from .dictionary import load_pronunciation_dict
from .kashi import resources as kashi_resources
from .text import find_run, is_kana


def _kana_only(text: str) -> bool:
    return bool(text) and all(is_kana(char) for char in text)


def _validate_nbest(nbest: int) -> None:
    if isinstance(nbest, bool) or not isinstance(nbest, int) or nbest < 1:
        raise ValueError("nbest must be a positive integer.")


@converter(id="japanese-kana", language="ja,jpn")
class JapaneseKanaConverter(Converter):
    """Convert literal kana or explicit backend pronunciations to dictionary paths.

    With double_written_sokuon, a closure and following syllable use one key
    such as "tta". Phonemes always come from the supplied dictionary.
    """

    def __init__(
        self,
        dict_path: str,
        *,
        double_written_sokuon: bool = False,
    ) -> None:
        self._script_dict = load_pronunciation_dict(dict_path)
        self._double_written_sokuon = double_written_sokuon

    def find(self, text: str) -> tuple[int, int] | None:
        return find_run(text, is_kana)

    def script_to_paths(self, script: str) -> list[G2PPath]:
        if script == "":
            return [[]]
        pronunciations = self._script_dict.get(script)
        if pronunciations is None:
            raise KeyError(f"Script token {script!r} not found in script-to-phoneme dict.")
        return [[G2PGroup(script, list(phones))] for phones in pronunciations]

    def _scripts_reading(self, scripts: tuple[str, ...]) -> G2PReading:
        paths: list[G2PPath] = []
        seen = set()
        for parts in product(*(self.script_to_paths(script) for script in scripts)):
            path = [group for part in parts for group in part]
            key = tuple((group.script, tuple(group.phonemes)) for group in path)
            if key not in seen:
                seen.add(key)
                paths.append(path)
        return G2PReading(paths=paths)

    def reading(self, text: str | KanaReading) -> G2PReading:
        """Convert a literal spelling or a reading with an explicit pronunciation."""
        if isinstance(text, KanaReading):
            text = text.pronunciation if text.pronunciation is not None else text.kana
        units = parse_kana(text, double_written_sokuon=self._double_written_sokuon)
        return self._scripts_reading(tuple(script for unit in units for script in unit.scripts))

    def _convert(self, text: str) -> list[G2PWord]:
        return [
            G2PWord(text[unit.start:unit.end], readings=[self._scripts_reading(unit.scripts)])
            for unit in parse_kana(text, double_written_sokuon=self._double_written_sokuon)
        ]

    def _convert_word(self, text: str) -> G2PWord | None:
        return G2PWord(text, readings=[self.reading(text)]) if text else None

    def convert_readings(
        self,
        segments: list[KanaSegment],
        candidates: list[list[KanaReading]],
        *,
        include_surface: bool = False,
        max_readings: int | None = None,
        primary_sokuon: bool = False,
    ) -> list[G2PWord]:
        """Resolve backend spellings using matching pronunciations and source spans.

        include_surface keeps the contextual and literal readings of kana words.
        Candidate order is preserved and unsupported alternatives are discarded.
        With primary_sokuon, only the first reading can join words by sokuon.
        """
        if len(segments) != len(candidates):
            raise ValueError("The backend must return candidates for every prepared segment.")
        rows: list[tuple[KanaSegment, list[str]]] = []
        for segment, readings in zip(segments, candidates):
            if include_surface and _kana_only(segment.surface):
                readings = []
                if _kana_only(segment.pron):
                    readings.append(KanaReading(segment.kana or segment.surface, segment.pron))
                readings.append(KanaReading(segment.surface, pronunciation=segment.surface))
            spellings = []
            for candidate in readings:
                spelling = candidate.kana
                if candidate.pronunciation is not None:
                    spelling = candidate.pronunciation
                elif (segment.kana and _kana_only(segment.pron)
                      and _hiragana(spelling) == _hiragana(segment.kana)):
                    spelling = segment.pron
                if _kana_only(spelling) and spelling not in spellings:
                    spellings.append(spelling)
            rows.append((segment, spellings))
        return self._render_words(
            rows, max_readings=max_readings,
            primary_sokuon=primary_sokuon and self._double_written_sokuon,
        )

    def _shares_unit(self, left: list[str], right: list[str], *, primary_sokuon: bool) -> bool:
        for index, (a, b) in enumerate(product(left, right)):
            # Secondary readings can still require a digraph or iteration mark.
            combine = self._double_written_sokuon and (not primary_sokuon or index == 0)
            try:
                units = parse_kana(a + b, double_written_sokuon=combine)
            except KeyError:
                continue
            if any(unit.start < len(a) < unit.end for unit in units):
                return True
        return False

    def _render_words(
        self, rows: list[tuple[KanaSegment, list[str]]], *, max_readings: int | None,
        primary_sokuon: bool,
    ) -> list[G2PWord]:
        joined: list[tuple[KanaSegment, list[str]]] = []
        silent = ""
        for segment, readings in rows:
            if not readings and not _kana_only(segment.surface):
                raise G2PConversionError([segment.surface])
            if joined and joined[-1][0].end + len(silent) == segment.start:
                previous, previous_readings = joined[-1]
                left = previous_readings or [previous.surface]
                right = readings or [segment.surface]
                # Keep intervening silent marks only if a unit spans them.
                if (primary_sokuon and right == [segment.surface]
                        and all(c in SILENT_KANA for c in segment.surface)):
                    silent += segment.surface
                    continue
                if silent:
                    left = [a + silent for a in left]
                if self._shares_unit(left, right, primary_sokuon=primary_sokuon):
                    joined.pop()
                    segment = KanaSegment(
                        previous.start, segment.end, previous.surface + silent + segment.surface,
                    )
                    readings = list(dict.fromkeys(a + b for a, b in product(left, right)))
            silent = ""
            joined.append((segment, readings))
        result: list[G2PWord] = []
        for segment, spellings in joined:
            if not spellings:
                result.extend(self._convert(segment.surface))
                continue
            readings = []
            seen = set()
            for spelling in spellings:
                try:
                    reading = self.reading(spelling)
                except KeyError:
                    continue
                key = tuple(tuple((group.script, tuple(group.phonemes)) for group in path)
                            for path in reading.paths)
                if key in seen:
                    continue
                seen.add(key)
                readings.append(reading)
                if max_readings is not None and len(readings) >= max_readings:
                    break
            if not readings:
                raise G2PConversionError([segment.surface])
            result.append(G2PWord(segment.surface, readings=readings))
        return result


def _is_japanese_char(char: str) -> bool:
    cp = ord(char)
    return (
        is_kana(char)
        or char in "々〆〇"
        or 0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2FA1F
        or 0x30000 <= cp <= 0x323AF
    )


class JapaneseReadingConverter(Converter):
    """Shared conversion flow for backends that produce Japanese kana readings."""

    _primary_sokuon = False

    def __init__(
        self, dict_path: str, *, double_written_sokuon: bool = False,
        max_readings: int | None = None, include_surface: bool = False,
    ) -> None:
        if max_readings is not None and max_readings < 1:
            raise ValueError("max_readings must be a positive integer.")
        self._double_written_sokuon = double_written_sokuon
        self._max_readings = max_readings
        self._include_surface = include_surface
        self._kana = JapaneseKanaConverter(
            dict_path, double_written_sokuon=double_written_sokuon,
        )

    def find(self, text: str) -> tuple[int, int] | None:
        return find_run(text, _is_japanese_char)

    @abstractmethod
    def _segments(self, text: str) -> list[KanaSegment]:
        """Return source words and any contextual kana/pronunciation metadata."""
        ...

    @abstractmethod
    def _readings(self, text: str, segments: list[KanaSegment]) -> list[list[KanaReading]]:
        """Return ordered candidates for the prepared source words."""
        ...

    @abstractmethod
    def _word_readings(self, text: str) -> list[KanaReading]:
        """Return candidates covering a caller-fixed word, or an empty list."""
        ...

    def _convert(self, text: str) -> list[G2PWord]:
        if not text:
            return []
        segments = prepare_kana_segments(
            [segment for segment in self._segments(text) if segment.surface.strip()],
            # A reading-based join needs both words' contextual pronunciations.
            double_written_sokuon=self._double_written_sokuon and not self._primary_sokuon,
        )
        return self._kana.convert_readings(
            segments, self._readings(text, segments),
            include_surface=self._include_surface, max_readings=self._max_readings,
            primary_sokuon=self._primary_sokuon,
        )

    def _convert_word(self, text: str) -> G2PWord | None:
        if not text:
            return None
        readings = self._word_readings(text)
        if readings:
            words = self._kana.convert_readings(
                [KanaSegment(0, len(text), text)], [readings], max_readings=self._max_readings,
            )
            return words[0]
        return compose_word(text, self._convert(text), max_readings=self._max_readings)


@converter(id="japanese-mecab", language="ja,jpn")
class JapaneseMecabConverter(JapaneseReadingConverter):
    """Segment full Japanese word forms and enumerate whole-word readings.

    MeCab supplies UniDic kana spellings and pronunciations. Source boundaries,
    romaji, dictionary alternatives and phoneme paths use the shared Japanese
    conversion flow.
    UniDic is loaded on first conversion and downloaded if needed.
    """

    def __init__(
        self,
        dict_path: str,
        *,
        nbest: int = 32,
        double_written_sokuon: bool = False,
        unidic_dir: str | None = None,
        unidic_version: str | None = None,
    ) -> None:
        _validate_nbest(nbest)
        super().__init__(dict_path, double_written_sokuon=double_written_sokuon)
        self._nbest = nbest
        self._unidic_dir = unidic_dir
        self._unidic_version = unidic_version
        self._tagger = None

    def __getstate__(self):
        # MeCab's native tagger cannot be pickled; each worker creates its own instance.
        state = self.__dict__.copy()
        state["_tagger"] = None
        return state

    def _get_tagger(self):
        if self._tagger is not None:
            return self._tagger
        self._tagger = create_tagger(self._unidic_dir, self._unidic_version)
        return self._tagger

    def _word_readings(self, text: str) -> list[KanaReading]:
        readings: list[KanaReading] = []
        for nodes in self._get_tagger().nbestToNodeList(text, self._nbest):
            if len(nodes) != 1 or nodes[0].surface != text:
                continue
            feature = nodes[0].feature
            pron = feature.pron
            if not pron or pron in ("*", "-"):
                continue
            kana = getattr(feature, "kana", "") or pron
            reading = KanaReading(kana, pron)
            if reading not in readings:
                readings.append(reading)
        return readings

    def _segments(self, text: str) -> list[KanaSegment]:
        segments: list[KanaSegment] = []
        cursor = 0
        # Snapshot nodes before N-best calls replace MeCab's lattice.
        for node in self._get_tagger()(text):
            surface = node.surface
            start = text.find(surface, cursor)
            if start < 0:
                raise ValueError(f"MeCab surface {surface!r} is not present in the input.")
            cursor = start + len(surface)
            pron = getattr(node.feature, "pron", "") or ""
            kana = getattr(node.feature, "kana", "") or ""
            segments.append(KanaSegment(start, cursor, surface, pron, kana))
        return segments

    def _readings(self, text: str, segments: list[KanaSegment]) -> list[list[KanaReading]]:
        return [self._word_readings(segment.surface) for segment in segments]


@converter(id="japanese-kashi", language="ja,jpn")
class JapaneseKashiConverter(JapaneseReadingConverter):
    """Score kana readings within UniDic word boundaries using kashi-g2p.

    Model and lexicon files are downloaded to a versioned cache on first use
    unless their paths are supplied. nbest limits UniDic analyses for fixed
    words. beam_size controls the model search and caps readings per word.
    """

    _primary_sokuon = True

    def __init__(
        self,
        dict_path: str,
        *,
        nbest: int = 32,
        double_written_sokuon: bool = False,
        unidic_dir: str | None = None,
        unidic_version: str | None = None,
        model_path: str | None = None,
        lexicon_path: str | None = None,
        cache_dir: str | None = None,
        prefer_dml: bool = False,
        beam_size: int = 16,
    ) -> None:
        _validate_nbest(nbest)
        self._nbest = nbest
        self._beam_size = max(1, int(beam_size))
        super().__init__(
            dict_path, double_written_sokuon=double_written_sokuon,
            max_readings=self._beam_size, include_surface=True,
        )
        cache = Path(cache_dir) if cache_dir else default_cache_dir() / "kashi"
        cache = cache / kashi_resources.RELEASE_TAG
        self._model_is_managed = model_path is None
        self._lexicon_is_managed = lexicon_path is None
        self._model_path = Path(model_path) if model_path else cache / "model.onnx"
        self._lexicon_path = Path(lexicon_path) if lexicon_path else cache / "lexicon.txz"
        self._prefer_dml = prefer_dml
        self._unidic_dir = unidic_dir
        self._unidic_version = unidic_version
        self._runtime = None
        self._segmenter = None

    def _get_segmenter(self):
        if self._segmenter is None:
            from .kashi.segmentation import UnidicSegmenter

            self._segmenter = UnidicSegmenter(self._unidic_dir, self._unidic_version)
        return self._segmenter

    def _get_runtime(self):
        if self._runtime is not None:
            return self._runtime
        if importlib.util.find_spec("onnxruntime") is None:
            raise ImportError(
                "japanese-kashi requires optional dependencies. Install them with: "
                'python -m pip install "g2pflow[all]"'
            )
        missing = [
            path for path, managed in (
                (self._model_path, self._model_is_managed),
                (self._lexicon_path, self._lexicon_is_managed),
            )
            if not managed and not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "kashi resource file not found: " + ", ".join(str(path) for path in missing)
            )
        self._fetch_managed()
        from .kashi.runtime import G2POnnxRuntime

        self._runtime = G2POnnxRuntime(
            model_path=self._model_path,
            bundle_path=self._lexicon_path,
            prefer_dml=self._prefer_dml,
        )
        return self._runtime

    def _fetch_managed(self) -> None:
        if self._model_is_managed:
            kashi_resources.install(
                kashi_resources.MODEL_URL, self._model_path,
                needed=kashi_resources.model_needs_download,
            )
        if self._lexicon_is_managed:
            kashi_resources.install(
                kashi_resources.LEXICON_URL, self._lexicon_path,
                needed=lambda path: not path.is_file(),
            )

    def _segments(self, text: str) -> list[KanaSegment]:
        return self._get_segmenter().segment(text)

    def _readings(self, text: str, segments: list[KanaSegment]) -> list[list[KanaReading]]:
        return [
            [KanaReading(candidate["reading"]) for candidate in word["candidates"]]
            for word in self._get_runtime().predict_words(text, segments, beam_size=self._beam_size)
        ]

    def _word_readings(self, text: str) -> list[KanaReading]:
        readings = self._get_segmenter().whole_word_readings(text, nbest=self._nbest)
        return [KanaReading(pron) for pron in readings]

    def __getstate__(self) -> dict:
        # Native handles are recreated in the receiving process.
        state = self.__dict__.copy()
        state["_runtime"] = None
        state["_segmenter"] = None
        return state
