import re

IPA_VOWELS_SET = {"a", "i", "u", "e", "o", "ə", "ɛ", "ɪ", "ʊ", "ɔ", "æ", "ɐ", "ɒ", "ɑ", "ʌ", "ɝ"}
IPA_SEMIVOWELS = {"j", "w"}
LAYER2_MULTI_CHAR_UNITS = (
    "eɪ", "oʊ", "aɪ", "aʊ", "ɔɪ", "ɑɪ", "ɑʊ",
    "əɪ", "ɛɪ", "əʊ", "eʊ", "ɛʊ",
)


def is_vowel_unit(u: str) -> bool:
    return any(ch in IPA_VOWELS_SET for ch in u)


def get_phoneme_class(u: str) -> str:
    if is_vowel_unit(u):
        return "V"
    if u in IPA_SEMIVOWELS:
        return "SV"
    return "C"


def split_layer2_phoneme(phoneme: str) -> list[str]:
    if not phoneme:
        return []
    if " " in phoneme.strip():
        return [u for u in phoneme.strip().split() if u]
    compact = "".join(phoneme.split())
    units = []
    i = 0
    while i < len(compact):
        matched = False
        for seq in LAYER2_MULTI_CHAR_UNITS:
            if compact.startswith(seq, i):
                units.append(seq)
                i += len(seq)
                matched = True
                break
        if not matched:
            units.append(compact[i])
            i += 1
    return units


ID_TRUE_HIATUS_LEMMAS = {"mau", "bau", "tau", "dai"}


def get_morpheme_boundaries(token: str, units: list[str], stemmer=None) -> list[int]:
    n = len(units)
    flags = [0] * n
    t = "".join(ch for ch in str(token).lower() if ch.isalpha())
    if n < 3 or not t:
        return flags

    # 1. Hiatus leksikal berdasarkan lemma (mau -> ma-u, bau -> ba-u, tau -> ta-u, dai -> da-i)
    lemma = stemmer.stem(t) if stemmer is not None else t
    if lemma in ID_TRUE_HIATUS_LEMMAS:
        for i in range(1, n):
            if is_vowel_unit(units[i - 1]) and is_vowel_unit(units[i]):
                flags[i] = 1
        return flags

    # 2. Prefiks produktif (di-, ke-, se-) sebelum vokal -> memicu hiatus (se-u-mur, ke-a-ku-an)
    for pref in ("di", "ke", "se"):
        if t.startswith(pref) and len(t) >= 4 and t[len(pref)] in "aiueo":
            if len(pref) < n:
                flags[len(pref)] = 1

    # 3. Sufiks '-i' setelah kata dasar berakhiran '-a' (cin-ta-i)
    if t.endswith("ai") and len(t) >= 5 and stemmer is not None:
        if lemma.endswith("a") and not lemma.endswith("ai"):
            flags[-1] = 1

    return flags


def extract_crf_unit_features(units: list[str], token: str = "", stemmer=None) -> tuple[list[dict], list[int]]:
    n = len(units)
    morph_bounds = get_morpheme_boundaries(token, units, stemmer=stemmer)
    classes = [get_phoneme_class(u) for u in units]
    feats = []

    for i in range(n):
        u = units[i]
        cls = classes[i]
        f = {
            "bias": 1.0,
            "u": u,
            "cls": cls,
            "is_morph_bound": morph_bounds[i],
            "pos_ratio": round(i / max(1, n - 1), 2),
            "len_units": n,
        }
        if i == 0:
            f["BOS"] = True
        else:
            f["u-1"] = units[i - 1]
            f["cls-1"] = classes[i - 1]
            f["pair-1"] = f"{units[i - 1]}_{u}"
            f["cls_pair-1"] = f"{classes[i - 1]}_{cls}"

        if i >= 2:
            f["u-2"] = units[i - 2]
            f["cls-2"] = classes[i - 2]

        if i == n - 1:
            f["EOS"] = True
        else:
            f["u+1"] = units[i + 1]
            f["cls+1"] = classes[i + 1]
            f["pair+1"] = f"{u}_{units[i + 1]}"
            f["cls_pair+1"] = f"{cls}_{classes[i + 1]}"

        if i + 2 < n:
            f["u+2"] = units[i + 2]
            f["cls+2"] = classes[i + 2]

        feats.append(f)

    return feats, morph_bounds