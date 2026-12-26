# Pipelines and resources

## Configuration and construction

`PreprocessorConfig` contains `id` and `kwargs={}`. `ConverterConfig` adds
`language=None`. `G2PPipelineConfig` contains `preprocessors=[]` and
`converters=[]`. They inherit directly from Pydantic `BaseModel`; validation,
serialization and default handling follow Pydantic 2.

```python
from g2pflow import G2PPipelineConfig, build_pipeline_from_config

config = G2PPipelineConfig.model_validate({
    "preprocessors": [{"id": "filter-punctuation"}, {"id": "lowercase"}],
    "converters": [{
        "id": "dictionary",
        "language": "en",
        "kwargs": {"dict_path": "@english.txt"},
    }],
})
pipeline = build_pipeline_from_config(config, root_path="resources")
words = pipeline.convert("Hello world", languages=["en"])
```

The corresponding single-component factories are
`build_preprocessor_from_config()` and `build_converter_from_config()`.
The factories accept `root_path`. Every string beginning with `@` inside
kwargs (including nested lists and dictionaries) is resolved against that root.
Ordinary relative paths remain relative to the current working directory.
The input configuration is not mutated.

YAML users can pass their loader's resulting dictionary to `model_validate()`.

## Components and resources

| Converter ID | Purpose | Caller-supplied resources |
| --- | --- | --- |
| `dictionary` | Word-to-phoneme dictionary | `dict_path` |
| `characters` | Character-to-phoneme mapping | `mapping` |
| `passthrough` | Return each token as its own phone | None |
| `chinese-pinyin` | Mandarin text through pinyin | Script-to-phone `dict_path` |
| `yue-jyutping` | Cantonese text through jyutping | Script-to-phone `dict_path` |
| `japanese-kana` | Kana through romaji | Script-to-phone `dict_path` |
| `japanese-mecab` | Japanese word segmentation and readings | Script-to-phone `dict_path`; optional `unidic_dir`, `unidic_version` |
| `japanese-kashi` | Japanese readings through kashi-g2p | Script-to-phone `dict_path`; optional `model_path`, `lexicon_path`, `unidic_dir`, `unidic_version` |
| `lstm` | Dictionary lookup and ONNX OOV inference | `model_path`; optional `dict_path` |

Preprocessors: `filter-punctuation`, `strip-whitespace`, `lowercase`,
`normalize-unicode`, and `remove-accents`.

## Routing and languages

For per-range language scopes, fixed word boundaries, direct multi-candidate
pronunciations and lossless serialization, see [PFML 1.0](pfml.md).
`pipeline.convert_pfml('<scope language="zh">你好</scope>')` uses the same
converters with explicit language routing. An outer `scope` sets the default
language. The optional `languages` argument filters only automatic text without
an effective language declaration, matching `convert()`; explicit declarations
take precedence. Scoped converters must declare that language;
configure `language` on neutral dictionary/LSTM converters before using them
inside a language scope.

`convert()` treats its input as one automatic text fragment, interpreting
characters such as `<` and `&` literally. Both entry points apply the same routing and
preprocessing rules to automatic text. Empty or whitespace-only input returns
`[]` without invoking preprocessors or requiring a converter.

Global preprocessors transform `[text]` into fragments. Within each fragment,
the earliest range claimed by a higher-priority converter is reserved for that
converter. Its left remainder goes to lower priorities; its right remainder
continues at the same priority. Unclaimed non-whitespace text is collected in
text order and raises `G2PConversionError` before conversion begins.

Each converter applies its own preprocessors to its claimed runs and can emit
zero or more words. Conversion errors propagate; they do not trigger fallback
to a lower-priority converter. The pipeline preserves the resulting word text,
candidate ordering and grouping. The converter base class filters silent groups
and paths, omits parents left empty, and fills missing display labels. A result
with no readings or a reading with no candidate paths raises `G2PConversionError`.
The same rules apply to direct converter calls and PFML results.

`languages=[...]` filters active converters. A converter's language is a tuple
of aliases, `None`, or `Language.ANY`. The first matching registered alias is
written onto each output word (the first registered alias if no filter is
provided). `None` is language-neutral. `Language.ANY`, used by `characters` and
`passthrough`, leaves language selection to downstream consumers. A non-null
configuration `language` overrides the registered language on that instance.

Defaults: Mandarin `zh,zho,cmn`; Cantonese `yue`; Japanese `ja,jpn`;
dictionary and LSTM converters are language-neutral. Specify `languages=["ja"]`
when Chinese and Japanese converters coexist and Japanese should claim kanji.
Non-whitespace automatic input with no active converter raises `ValueError`,
including when the converter list is empty.

## Pronunciation dictionaries

Dictionary files are UTF-8, with a key, a tab, and space-separated phones:

```text
hello	hh ax l ow
hello(1)	hh eh l ow
world	w er l d
```

`DictionaryConverter` is case-insensitive and treats trailing `(N)` or ` (N)`
as pronunciation variants. Duplicate entries preserve their order. The shared
`load_pronunciation_dict()` accumulates duplicate keys without performing that
suffix normalization. Entries without phones are skipped.

Mandarin, Cantonese and Kana converters take a required `dict_path` mapping
pinyin, jyutping or romaji to the desired phonemes. Those mappings are not
bundled: the calling application controls its phoneme inventory. Unsupported
script keys raise `KeyError`. Mandarin/Cantonese prefer phrase-context readings,
then preserve other supported readings in order. Their character and phrase
reading data are bundled with the package.

Kana conversion keeps digraphs together and maps hiragana and katakana to
romaji dictionary keys. Long-vowel marks and standalone handakuten produce no
phonemes and are omitted from output.

`double_written_sokuon=False` looks up a sokuon as `cl` separately from the
following kana. With `True`, the sokuon and following consonant-leading kana
form one pronunciation unit and use a combined dictionary key: for example,
`った` uses `tta`, and `っきゃ` uses `kkya`. Skipped long-vowel marks and standalone
handakuten do not interrupt that lookup. A trailing sokuon or one before a vowel
continues to use `cl`.

The option changes only pronunciation-script spelling and grouping. Every
phoneme sequence, including all alternatives, comes unchanged from the dictionary
entry; no consonant phoneme is inserted or doubled. For example, `tta\tcl t a`
produces `script="tta"` and `phonemes=["cl", "t", "a"]`. For `japanese-kana`,
a missing combined key raises `KeyError`. Both `japanese-mecab` and
`japanese-kashi` skip candidates with missing keys and preserve the order of
the remaining readings. If no candidate can be converted, they raise
`G2PConversionError`. A missing combined key never triggers a retry with
separate keys. Leave `double_written_sokuon=False` for dictionaries that use
`cl` as a separate phoneme group.

## Japanese MeCab and UniDic

`japanese-mecab` accepts
`dict_path`, `nbest=32`, `double_written_sokuon=False`, `unidic_dir=None` and
`unidic_version=None`.
MeCab supplies word boundaries and UniDic readings; the shared Kana converter
maps their pronunciations to dictionary paths. `nbest` controls how many UniDic
analyses are considered for each word. Candidates must cover the whole word as
one node. Empty, placeholder and duplicate readings are discarded.

UniDic is loaded on first conversion. Set `unidic_dir` to use a local full
dictionary directory without downloading. Otherwise, set `unidic_version`
to select a release or omit it to use the default. The full dictionary is
downloaded if it is not cached. See the
[version catalog](../src/g2pflow/converters/_unidic.py) for the default and
available releases. Automatic downloads require network access and a writable
cache directory; set `G2PFLOW_CACHE_DIR` to choose the cache root.

Pure Kana without dictionary readings uses literal Kana conversion. Unreadable
non-Kana words raise `G2PConversionError`.

## kashi-g2p (Japanese)

Install `g2pflow[all]` for neural inference. `japanese-kashi` accepts the same
options as [`japanese-mecab`](#japanese-mecab-and-unidic), plus `model_path=None`,
`lexicon_path=None`, `cache_dir=None`, `prefer_dml=False` and `beam_size=16`.
UniDic determines word boundaries. The model scores candidate readings within
each word using sentence context. `beam_size` controls the model search and
limits the final readings per word. Kana words prefer UniDic's contextual
pronunciation and also retain their literal spelling. `beam_size=1` keeps the
first supported reading.

For `convert_word()` and PFML `<word>`, `nbest=32` limits the UniDic analyses
checked for a whole-word reading. If none covers the entire word, Kashi
combines readings from the model's internal segments. Ordinary sentence
conversion uses the model directly.

The shared Kana converter turns readings into romaji keys and phoneme paths
from `dict_path`. Set `double_written_sokuon=True` if your dictionary uses
combined keys such as `tta`. Kashi uses the first reading of each adjacent
word to decide whether a sokuon joins them. For example, `行っ` and `た` with
the reading `いった` form one word with keys `i` and `tta`. Kana words keep
their contextual pronunciation through a join. If UniDic reads `そう` as
`ソー` in `あっそう`, the first path uses `a sso`, with `a sso u` available
as a literal alternative when the dictionary and beam size allow it.
Explicit PFML `<word>` boundaries stay separate.

The model and lexicon are loaded when inference is needed. Omitted paths use files
downloaded from the kashi-g2p release into a versioned directory under
`cache_dir`. Its default is `~/.cache/g2pflow/kashi`, or
`$G2PFLOW_CACHE_DIR/kashi` when that environment variable is set. Explicit
`model_path` and `lexicon_path` values must point to existing files. UniDic
uses the same directory and download options described above.
Set `prefer_dml=True` to use DirectML when available on Windows.

Japanese reading converters claim Japanese-script runs. Use other converters
for Latin text and digits in mixed input, and preprocess punctuation as needed.

## LSTM ONNX inference

Install `g2pflow[all]` for neural inference. The converter accepts `model_path`, `dict_path=None`,
and `beam_size=16`. Its model directory must contain `encoder.onnx`,
`decoder.onnx`, `char.json` and `phonemes.json`, in the
[LstmG2p](https://github.com/wolfgitpr/LstmG2p) format. No model is bundled or
automatically downloaded.

Vocabulary JSON is read during construction. Inference resources are loaded
on the first OOV inference. Dictionary hits work without the optional runtime
dependencies. Beam
results are ordered by mean log probability including EOS in the length, with
special tokens removed and duplicate phone sequences collapsed in rank order.
Use `beam_size=1` for greedy decoding. Native sessions and MeCab taggers are
excluded when pickling and recreated when needed in the receiving process.
