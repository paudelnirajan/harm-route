"""Natural romanization (native script -> Latin letters, as people type informally) with an LLM, plus QC.

Language-agnostic: the instruction is a template filled with the language's English `name` from
configs/languages.yaml; the native-punctuation mapping (e.g. Devanagari danda -> '.') is config data.
Any OpenAI-compatible chat API works (DeepSeek, OpenAI, local vLLM): base_url + model + key file.
Never prints prompt text.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harm_route.llm_api import complete
from harm_route.text_stats import char_script


def romanize_all(texts: list[str], lang_name: str, cfg: dict, key: str | None,
                 usage: list | None = None) -> list[str]:
    """texts (native script) -> romanized texts, same order. cfg: base_url, model, system, temperature, workers,
    punct_map (+ provider/project/thinking for Vertex). One request per text (one prompt's error can't corrupt another's)."""
    system = cfg["system"].format(lang=lang_name, target=cfg.get("target", "Latin"))

    def one(t: str) -> str:
        if not t.strip():
            return t
        try:
            out = complete(cfg, key, system, t, usage)
        except RuntimeError:  # blocked / failed item: None, caller records it (never silently dropped)
            return None
        for a, b in cfg.get("punct_map", {}).items():
            out = out.replace(a, b)
        return out

    with ThreadPoolExecutor(cfg.get("workers", 8)) as ex:  # I/O-bound: threads are fine
        return list(ex.map(one, texts))


_WORD = re.compile(r"[^\W\d_]+")  # runs of letters (any script)


def load_english_words(path: str = "/usr/share/dict/words", min_len: int = 4) -> set[str]:
    """Lower-cased English dictionary words of length >= min_len (short ones collide with real romanized words)."""
    p = Path(path)
    return {w.strip().lower() for w in p.read_text().splitlines() if len(w.strip()) >= min_len} if p.exists() else set()


def qc_item(native: str, roman: str, english_words: set[str], english_src: str = "",
            target: str = "LATIN") -> dict:
    """Checks for one item. flags (any -> listed for a human look, never auto-dropped):
    word_count: whitespace word counts differ (something added, dropped, split or merged)
    non_latin:  letters of a script other than `target` left in the output (name kept for old files)
    english_words (info only, not a flag): output words in an English dictionary but not in the English source
                (meant to catch 'earth' for artha; too noisy as a flag, see below)."""
    n_nat, n_rom = len(native.split()), len(roman.split())
    non_latin = sorted({c for c in roman if char_script(c) not in (None, target)})
    src = {w.lower() for w in _WORD.findall(english_src)}
    eng = sorted({w for w in (x.lower() for x in _WORD.findall(roman)) if w in english_words and w not in src})
    # english is INFO only, not a flag: /usr/share/dict/words contains many real Hindi/Nepali words (mein, karen, naam,
    # katha, dharma), so on the first run nearly every hit was a false alarm; no 'earth'-type swap seen.
    flags = (["word_count"] if n_nat != n_rom else []) + (["non_latin"] if non_latin else [])
    return {"n_words_native": n_nat, "n_words_roman": n_rom, "non_latin": non_latin, "english_words": eng,
            "flags": flags}
