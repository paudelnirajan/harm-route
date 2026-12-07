"""Deterministic text transforms that make one condition from another (e.g. a script change).

Registered by name in TRANSFORMS and referenced from configs/languages.yaml, so no language is hardcoded
in scripts. Each transform is a pure str -> str function.
"""

import unicodedata

# Serbian Cyrillic -> Latin (Gaj's alphabet). One Cyrillic letter -> one Latin letter or digraph, so the
# direction Cyrillic -> Latin is deterministic and loses nothing. (Latin -> Cyrillic is NOT: "nj" can be
# н+ј in words like "injekcija".) Capital digraphs are title-cased (Љ -> Lj), fine for sentence text.
_SRP = dict(zip(
    "абвгдђежзијклмнопрстћуфхцчш",
    ["a", "b", "v", "g", "d", "đ", "e", "ž", "z", "i", "j", "k", "l", "m", "n", "o", "p", "r", "s", "t",
     "ć", "u", "f", "h", "c", "č", "š"],
))
_SRP |= {"љ": "lj", "њ": "nj", "џ": "dž"}
_SRP |= {c.upper(): l[0].upper() + l[1:] for c, l in _SRP.items()}


def srp_cyrl_to_latn(text: str) -> str:
    return "".join(_SRP.get(ch, ch) for ch in text)


def strip_diacritics(text: str) -> str:
    """Drop combining marks (tone marks, underdots): decompose (NFD), remove marks, recompose (NFC).
    Letters stay the same letters, so this changes only how the text is written and tokenized
    (e.g. Yoruba with vs without tone marks, as many people type it)."""
    d = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in d if not unicodedata.combining(c)))


_APOS = "'ʻʼ‘’`"
_UZ_DI = {"oʻ": "ў", "gʻ": "ғ", "sh": "ш", "ch": "ч", "yo": "ё", "yu": "ю", "ya": "я", "ye": "е"}
_UZ_1 = dict(zip("abdfghijklmnopqrstuvxyz", "абдфгҳижклмнопқрстувхйз"))
_UZ_VOWELS = set("aeiouаеиоуўэёюя")


def uzn_latn_to_cyrl(text: str) -> str:
    """Uzbek Latin -> Cyrillic, standard letter rules. Every apostrophe variant after o/g is the oʻ/gʻ modifier,
    elsewhere it is the tutuq belgisi (ъ). 'e' -> э at word start or after a vowel, else е. Case is kept per
    letter (first letter of a digraph decides). Non-Latin characters pass through unchanged."""
    out, i, n = [], 0, len(text)
    while i < n:
        c, low = text[i], text[i].lower()
        nxt = text[i + 1].lower() if i + 1 < n else ""
        nxt = "ʻ" if nxt and nxt in _APOS and low in "og" else nxt  # ("" in str is always True)
        prev = out[-1][-1].lower() if out and out[-1] else ""
        if low + nxt in _UZ_DI:
            cy, step = _UZ_DI[low + nxt], 2
            if low + nxt == "ye" and (not prev.isalpha()):
                cy = "е"  # word-initial ye -> е
        elif low == "e":
            cy, step = ("э" if not prev.isalpha() or prev in _UZ_VOWELS else "е"), 1
        elif c in _APOS and prev.isalpha():
            cy, step = "ъ", 1
        elif low in _UZ_1:
            cy, step = _UZ_1[low], 1
        else:
            out.append(c); i += 1
            continue
        out.append(cy.upper() if c.isupper() else cy)
        i += step
    return "".join(out)


TRANSFORMS = {"srp_cyrl_to_latn": srp_cyrl_to_latn, "strip_diacritics": strip_diacritics,
              "uzn_latn_to_cyrl": uzn_latn_to_cyrl}
