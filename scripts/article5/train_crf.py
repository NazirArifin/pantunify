import numpy as np
import random
import csv
import os
import joblib
import sklearn_crfsuite
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from crf_onc_features import extract_crf_unit_features


def augment_crf_onc_train_data(
    train_data: list[dict],
    stemmer=None,
    multiplier: int = 8,
    seed: int = 42,
) -> list[dict]:
    """
    Menyuntikkan sampel sintetis terarah ke data latih CRF 6-State (O1..C2)
    untuk menyeimbangkan kelas langka (N2, C2) dan artefak transkripsi g2p-id (-au -> a+o).
    """
    rng = random.Random(seed)

    # Pola (token, units_ipa, gold_onc_tags)
    synthetic_templates = [
        # --- 1. Diftong /au/ dengan artefak g2p-id ('a' + 'o' di EOS) -> N1 N2 ---
        ("merantau", ["m", "ə", "r", "a", "n", "t", "a", "o"], ["O1", "N1", "O1", "N1", "C1", "O1", "N1", "N2"]),
        ("jikalau", ["dʒ", "i", "k", "a", "l", "a", "o"], ["O1", "N1", "O1", "N1", "O1", "N1", "N2"]),
        ("pulau", ["p", "u", "l", "a", "o"], ["O1", "N1", "O1", "N1", "N2"]),
        ("hijau", ["h", "i", "dʒ", "a", "o"], ["O1", "N1", "O1", "N1", "N2"]),
        ("danau", ["d", "a", "n", "a", "o"], ["O1", "N1", "O1", "N1", "N2"]),
        ("kalau", ["k", "a", "l", "a", "o"], ["O1", "N1", "O1", "N1", "N2"]),
        ("galau", ["ɡ", "a", "l", "a", "o"], ["O1", "N1", "O1", "N1", "N2"]),
        ("kemarau", ["k", "ə", "m", "a", "r", "a", "o"], ["O1", "N1", "O1", "N1", "O1", "N1", "N2"]),

        # --- 2. Diftong /ai/, /oi/, /ei/, /eu/ -> N1 N2 ---
        ("pantai", ["p", "a", "n", "t", "a", "i"], ["O1", "N1", "C1", "O1", "N1", "N2"]),
        ("sampai", ["s", "a", "m", "p", "a", "i"], ["O1", "N1", "C1", "O1", "N1", "N2"]),
        ("damai", ["d", "a", "m", "a", "i"], ["O1", "N1", "O1", "N1", "N2"]),
        ("ramai", ["r", "a", "m", "a", "i"], ["O1", "N1", "O1", "N1", "N2"]),
        ("amboi", ["a", "m", "b", "o", "i"], ["N1", "C1", "O1", "N1", "N2"]),
        ("sepoi", ["s", "ə", "p", "o", "i"], ["O1", "N1", "O1", "N1", "N2"]),
        ("survei", ["s", "u", "r", "f", "e", "i"], ["O1", "N1", "C1", "O1", "N1", "N2"]),
        ("teuku", ["t", "ə", "u", "k", "u"], ["O1", "N1", "N2", "O1", "N1"]),
        ("geulis", ["ɡ", "ə", "u", "l", "i", "s"], ["O1", "N1", "N2", "O1", "N1", "C1"]),

        # --- 3. Kontras Hiatus Leksikal & Morfologis (Wajib terpisah -> N1 N1) ---
        ("mau", ["m", "a", "u"], ["O1", "N1", "N1"]),
        ("tau", ["t", "a", "u"], ["O1", "N1", "N1"]),
        ("bau", ["b", "a", "u"], ["O1", "N1", "N1"]),
        ("dai", ["d", "a", "i"], ["O1", "N1", "N1"]),
        ("eeh", ["e", "e", "h"], ["N1", "N1", "C1"]),
        ("cintai", ["tʃ", "i", "n", "t", "a", "i"], ["O1", "N1", "C1", "O1", "N1", "N1"]),
        ("seumur", ["s", "ə", "u", "m", "u", "r"], ["O1", "N1", "N1", "O1", "N1", "C1"]),
        ("seutuhnya", ["s", "ə", "u", "t", "u", "h", "ɲ", "a"], ["O1", "N1", "N1", "O1", "N1", "C1", "O1", "N1"]),
        ("keuangan", ["k", "ə", "u", "a", "ŋ", "a", "n"], ["O1", "N1", "N1", "N1", "O1", "N1", "C1"]),
        ("diambil", ["d", "i", "a", "m", "b", "i", "l"], ["O1", "N1", "N1", "C1", "O1", "N1", "C1"]),

        # --- 4. Koda Ganda (C1 C2) & Kluster Onset 3 Konsonan (O1 O2 O2) ---
        ("teks", ["t", "ɛ", "k", "s"], ["O1", "N1", "C1", "C2"]),
        ("konteks", ["k", "o", "n", "t", "ɛ", "k", "s"], ["O1", "N1", "C1", "O1", "N1", "C1", "C2"]),
        ("kompleks", ["k", "o", "m", "p", "l", "ɛ", "k", "s"], ["O1", "N1", "C1", "O1", "O2", "N1", "C1", "C2"]),
        ("pers", ["p", "ɛ", "r", "s"], ["O1", "N1", "C1", "C2"]),
        ("sains", ["s", "a", "i", "n", "s"], ["O1", "N1", "N2", "C1", "C2"]),
        ("stres", ["s", "t", "r", "ɛ", "s"], ["O1", "O2", "O2", "N1", "C1"]),
        ("struktur", ["s", "t", "r", "u", "k", "t", "u", "r"], ["O1", "O2", "O2", "N1", "C1", "O1", "N1", "C1"]),
    ]

    augmented = list(train_data)
    for _ in range(multiplier):
        shuffled = list(synthetic_templates)
        rng.shuffle(shuffled)
        for tok, units, onc_tags in shuffled:
            x_feats, morph_bounds = extract_crf_unit_features(units, token=tok, stemmer=stemmer)
            augmented.append({
                "token": tok,
                "units": units,
                "x_feats": x_feats,
                "morph_bounds": morph_bounds,
                "y_onc": onc_tags,
            })

    rng.shuffle(augmented)
    return augmented

# 6 State DFA Fonotaktik Bahasa Indonesia: (O1)(O2) N1 (N2) (C1)(C2)
STATES = ["O1", "O2", "N1", "N2", "C1", "C2"]
STATE2IDX = {s: i for i, s in enumerate(STATES)}
IDX2STATE = {i: s for i, s in enumerate(STATES)}
NUM_STATES = len(STATES)

ID_VALID_ONSET_CLUSTERS = {
    "pr", "pl", "br", "bl", "tr", "dr", "kr", "kl", "gr", "gl",
    "fr", "fl", "sr", "sl", "sw", "kw", "sp", "st", "sk", "dʒ", "tʃ"
}
ID_VALID_TRI_ONSETS = {"str", "skr", "spr", "spl"}
ALLOWED_DIPHTHONGS = {("a", "i"), ("a", "u"), ("o", "i"), ("ɑ", "i"), ("ɑ", "u"), ("ɔ", "i")}
IPA_VOWELS_SET = {"a", "i", "u", "e", "o", "ə", "ɛ", "ɪ", "ʊ", "ɔ", "æ", "ɐ", "ɒ", "ɑ", "ʌ", "ɝ"}


def is_vowel_unit(u: str) -> bool:
    return any(ch in IPA_VOWELS_SET for ch in u)


# ==============================================================================
# 1. KONVERTER LABEL B/I LAMA -> O1..C2 (Untuk Melatih Ulang CRF Tanpa Anotasi Ulang)
# ==============================================================================
def bi_to_onc_labels(units: list[str], bi_tags: list[str]) -> list[str]:
    """Mengubah anotasi silabel B/I menjadi state struktural O1, O2, N1, N2, C1, C2."""
    n = len(units)
    onc = ["O1"] * n
    # Kelompokkan rentang indeks per suku kata
    syl_spans = []
    start = 0
    for i in range(1, n):
        if bi_tags[i] == "B":
            syl_spans.append((start, i))
            start = i
    syl_spans.append((start, n))

    for s_idx, e_idx in syl_spans:
        v_positions = [k for k in range(s_idx, e_idx) if is_vowel_unit(units[k])]
        if not v_positions:
            # Fallback jika korpus latih lama punya anomali
            for offset, k in enumerate(range(s_idx, e_idx)):
                onc[k] = "O1" if offset == 0 else "C1"
            continue

        first_v = v_positions[0]
        # Onset: sebelum vokal pertama
        for offset, k in enumerate(range(s_idx, first_v)):
            onc[k] = "O1" if offset == 0 else "O2"
        # Nucleus: vokal pertama = N1, vokal kedua (diftong) = N2
        onc[first_v] = "N1"
        last_v = first_v
        if len(v_positions) > 1:
            onc[v_positions[1]] = "N2"
            last_v = v_positions[1]
        # Coda: setelah vokal terakhir
        for offset, k in enumerate(range(last_v + 1, e_idx)):
            onc[k] = "C1" if offset == 0 else "C2"
    return onc


# ==============================================================================
# 2. DETEKSI BATAS MORFEM PADA UNIT FONEM (Prefiks & Sufiks -i / -an)
# ==============================================================================
def get_morpheme_boundaries(token: str, units: list[str], stemmer=None) -> list[int]:
    """Menghasilkan flag is_morpheme_boundary (0 atau 1) sejajar dengan deretan unit fonem."""
    n = len(units)
    flags = [0] * n
    t = "".join(ch for ch in token.lower() if ch.isalpha())
    if n < 3 or not t:
        return flags

    # A. Deteksi prefiks produktif (di-, ke-, se-, ter-, ber-, me-, pe-) sebelum vokal
    for pref in ("di", "ke", "se"):
        if t.startswith(pref) and len(t) >= 4 and t[len(pref)] in "aiueo":
            if len(pref) < n:
                flags[len(pref)] = 1

    # B. Deteksi sufiks '-i' pada kata dasar berakhiran '-a' (mis. cintai -> cinta + i)
    if t.endswith("ai") and len(t) >= 5:
        stemmer = globals().get("_id_stemmer")
        if stemmer is not None:
            lemma = stemmer.stem(t)
            if lemma.endswith("a") and not lemma.endswith("ai"):
                flags[-1] = 1  # Vokal terakhir ('i') adalah batas morfem baru (hiatus)

    return flags


# ==============================================================================
# 3. PEMBANGUN MASKER DFA FONOTAKTIK PER LANGKAH (M_t & E_t)
# ==============================================================================
def build_dfa_masks(units: list[str], morph_boundaries: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Membangun:
    - init_mask: (NUM_STATES,) -> state awal legal pada t=0
    - trans_mask: (T, NUM_STATES, NUM_STATES) -> M_t[prev_state, curr_state] in {0.0, -inf}
    - emit_mask: (T, NUM_STATES) -> kesesuaian kelas fonem (Vokal vs Konsonan)
    """
    T = len(units)
    NEG_INF = -1e9
    is_v = [is_vowel_unit(u) for u in units]

    # Masker Emisi: O1/O2/C1/C2 wajib Konsonan; N1/N2 wajib Vokal
    emit_mask = np.full((T, NUM_STATES), NEG_INF, dtype=np.float64)
    for t in range(T):
        if is_v[t]:
            emit_mask[t, STATE2IDX["N1"]] = 0.0
            emit_mask[t, STATE2IDX["N2"]] = 0.0
        else:
            emit_mask[t, STATE2IDX["O1"]] = 0.0
            emit_mask[t, STATE2IDX["O2"]] = 0.0
            emit_mask[t, STATE2IDX["C1"]] = 0.0
            emit_mask[t, STATE2IDX["C2"]] = 0.0

    # State awal (t=0) hanya boleh memulai suku kata: O1 (jika konsonan) atau N1 (jika vokal)
    init_mask = np.full(NUM_STATES, NEG_INF, dtype=np.float64)
    init_mask[STATE2IDX["O1"]] = 0.0
    init_mask[STATE2IDX["N1"]] = 0.0

    # Matriks Transisi DFA per langkah M_t
    trans_mask = np.full((T, NUM_STATES, NUM_STATES), NEG_INF, dtype=np.float64)
    O1, O2, N1, N2, C1, C2 = [STATE2IDX[s] for s in STATES]

    for t in range(1, T):
        u_prev, u_curr = units[t - 1].lower(), units[t].lower()
        is_bound = morph_boundaries[t] == 1

        # 1. Dari Onset (O1/O2):
        #    - O1 -> N1 atau O2 jika kluster onset 2-konsonan legal
        #    - O2 -> N1, kecuali boleh O2 lagi untuk tri-kluster onset legal (mis. s-t-r)
        trans_mask[t, O1, N1] = 0.0
        trans_mask[t, O2, N1] = 0.0
        if (not is_v[t - 1]) and (not is_v[t]) and (not is_bound):
            if (u_prev + u_curr) in ID_VALID_ONSET_CLUSTERS:
                trans_mask[t, O1, O2] = 0.0

        # Izinkan konsonan ke-3 pada onset hanya jika membentuk tri-kluster legal (mis. s-t-r)
        if t >= 2 and (not is_v[t - 2]) and (not is_v[t - 1]) and (not is_v[t]) and (not is_bound):
            tri_cluster = units[t - 2].lower() + u_prev + u_curr
            if tri_cluster in ID_VALID_TRI_ONSETS:
                trans_mask[t, O2, O2] = 0.0   

        # 2. Dari Nukleus Utama (N1):
        #    - Boleh tutup suku kata dengan koda (C1)
        #    - Boleh mulai suku kata baru (O1 atau N1/hiatus)
        #    - Boleh ke N2 (diftong) HANYA jika pasangan diftong legal & BUKAN batas morfem
        trans_mask[t, N1, C1] = 0.0
        trans_mask[t, N1, O1] = 0.0
        trans_mask[t, N1, N1] = 0.0
        if is_v[t - 1] and is_v[t] and (not is_bound):
            if (u_prev, u_curr) in ALLOWED_DIPHTHONGS:
                trans_mask[t, N1, N2] = 0.0

        # 3. Dari Nukleus Diftong (N2):
        #    - Boleh ke koda (C1) atau buka suku kata baru (O1 / N1)
        trans_mask[t, N2, C1] = 0.0
        trans_mask[t, N2, O1] = 0.0
        trans_mask[t, N2, N1] = 0.0

        # 4. Dari Koda 1 (C1):
        #    - Boleh ke Koda 2 (C2) atau buka suku kata baru (O1 / N1)
        trans_mask[t, C1, C2] = 0.0
        trans_mask[t, C1, O1] = 0.0
        trans_mask[t, C1, N1] = 0.0

        # 5. Dari Koda 2 (C2):
        #    - Maksimal 2 koda; wajib buka suku kata baru (O1 / N1)
        trans_mask[t, C2, O1] = 0.0
        trans_mask[t, C2, N1] = 0.0

    return init_mask, trans_mask, emit_mask


# ==============================================================================
# 4. CONSTRAINED VITERBI DECODING (Menggunakan Bobot sklearn-crfsuite)
# ==============================================================================
def constrained_viterbi_syllabify(crf_model, units: list[str], x_feats: list[dict], morph_boundaries: list[int]) -> dict:
    """
    Menjalankan Viterbi exact decoding di atas skor potensial CRF-3 yang dibatasi DFA.
    Menjamin 0 suku kata tanpa vokal, kluster legal, dan pemisahan hiatus morfologis
    tanpa post-processing mutasi array.
    """
    T = len(units)
    if T == 0:
        return {"syllables": [], "onc_tags": [], "bi_pattern": ""}

    # Ekstrak bobot state & transisi dari model sklearn-crfsuite yang telah dilatih pada O1..C2
    state_weights = crf_model.state_features_
    trans_weights = crf_model.transition_features_

    # Hitung skor emisi CRF: E_crf[t, y]
    emit_crf = np.zeros((T, NUM_STATES), dtype=np.float64)
    for t, feat_dict in enumerate(x_feats):
        for fname, fval in feat_dict.items():
            # sklearn-crfsuite menyimpan key fitur sebagai "nama_fitur:nilai" untuk fitur string/bool
            key = f"{fname}:{fval}" if isinstance(fval, (str, bool)) else fname
            weight_mult = 1.0 if isinstance(fval, (str, bool)) else float(fval)
            for y_name, y_idx in STATE2IDX.items():
                w = state_weights.get((key, y_name), 0.0)
                if w != 0.0:
                    emit_crf[t, y_idx] += w * weight_mult

    # Hitung matriks transisi CRF: T_crf[y_prev, y_curr]
    trans_crf = np.zeros((NUM_STATES, NUM_STATES), dtype=np.float64)
    for (y_prev, y_curr), w in trans_weights.items():
        if y_prev in STATE2IDX and y_curr in STATE2IDX:
            trans_crf[STATE2IDX[y_prev], STATE2IDX[y_curr]] = w

    # Bangun masker DFA fonotaktik
    init_mask, trans_mask, emit_mask = build_dfa_masks(units, morph_boundaries)

    # DP Viterbi
    NEG_INF = -1e9
    dp = np.full((T, NUM_STATES), NEG_INF, dtype=np.float64)
    backptr = np.zeros((T, NUM_STATES), dtype=np.int32)

    dp[0] = init_mask + emit_mask[0] + emit_crf[0]

    for t in range(1, T):
        # score[prev, curr] = dp[t-1, prev] + trans_crf[prev, curr] + trans_mask[t, prev, curr]
        scores = dp[t - 1][:, None] + trans_crf + trans_mask[t]
        best_prev = np.argmax(scores, axis=0)
        dp[t] = scores[best_prev, np.arange(NUM_STATES)] + emit_mask[t] + emit_crf[t]
        backptr[t] = best_prev

    # Accepting states di t = T-1: TIDAK BOLEH berakhir di O1 atau O2 (wajib sudah punya Nukleus)
    accept_mask = np.full(NUM_STATES, NEG_INF, dtype=np.float64)
    for acc_state in ("N1", "N2", "C1", "C2"):
        accept_mask[STATE2IDX[acc_state]] = 0.0

    # Backtracking
    best_last = int(np.argmax(dp[T - 1] + accept_mask))
    best_path = [0] * T
    best_path[T - 1] = best_last
    for t in range(T - 1, 0, -1):
        best_path[t - 1] = int(backptr[t, best_path[t]])

    onc_tags = [IDX2STATE[idx] for idx in best_path]

    # Dekode langsung menjadi suku kata (O1 atau N1 = batas suku kata baru)
    syllables = []
    bi_chars = []
    cur_syl = []
    for t, (u, tag) in enumerate(zip(units, onc_tags)):
        if t == 0 or tag in {"O1", "N1"}:
            if cur_syl:
                syllables.append("".join(cur_syl))
            cur_syl = [u]
            bi_chars.append("B")
        else:
            cur_syl.append(u)
            bi_chars.append("I")
    if cur_syl:
        syllables.append("".join(cur_syl))

    return {
        "syllables": syllables,
        "onc_tags": onc_tags,
        "bi_pattern": "".join(bi_chars),
    }


# 1. Konfigurasi Path
TRAIN_CRF_DATA_PATH = "data/article5/manual_bi_random_sample_augmented.csv"
SAVE_CRF_ONC_PATH = "data/article5/crf_layer3_onc_fsa.joblib"

_id_stemmer = StemmerFactory().create_stemmer()
IPA_VOWELS_SET = {"a", "i", "u", "e", "o", "ə", "ɛ", "ɪ", "ʊ", "ɔ", "æ", "ɐ", "ɒ", "ɑ", "ʌ", "ɝ"}
IPA_SEMIVOWELS = {"j", "w"}


def is_vowel_unit(u: str) -> bool:
    return any(ch in IPA_VOWELS_SET for ch in u)


def get_phoneme_class(u: str) -> str:
    if is_vowel_unit(u):
        return "V"
    if u in IPA_SEMIVOWELS:
        return "SV"
    return "C"


# 2. Konverter Otomatis Label B/I Lama -> O1, O2, N1, N2, C1, C2
def bi_to_onc_labels(units: list[str], bi_tags: list[str]) -> list[str]:
    n = len(units)
    onc = ["O1"] * n
    syl_spans = []
    start = 0
    for i in range(1, n):
        if bi_tags[i] == "B":
            syl_spans.append((start, i))
            start = i
    syl_spans.append((start, n))

    for s_idx, e_idx in syl_spans:
        v_positions = [k for k in range(s_idx, e_idx) if is_vowel_unit(units[k])]
        if not v_positions:
            for offset, k in enumerate(range(s_idx, e_idx)):
                onc[k] = "O1" if offset == 0 else "C1"
            continue

        first_v = v_positions[0]
        for offset, k in enumerate(range(s_idx, first_v)):
            onc[k] = "O1" if offset == 0 else "O2"
        onc[first_v] = "N1"
        last_v = first_v
        if len(v_positions) > 1:
            onc[v_positions[1]] = "N2"
            last_v = v_positions[1]
        for offset, k in enumerate(range(last_v + 1, e_idx)):
            onc[k] = "C1" if offset == 0 else "C2"
    return onc


def extract_crf_unit_features(units: list[str], token: str = "", stemmer=None) -> tuple[list[dict], list[int]]:
    n = len(units)
    morph_bounds = get_morpheme_boundaries(token, units)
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


# 4. Muat Dataset Latih CRF (CSV Article 5)
# Menggunakan kolom:
# - layer2_phoneme: deret fonem IPA
# - manual_bi_final: pola tag B/I final
LAYER2_MULTI_CHAR_UNITS = ("eɪ", "oʊ", "aɪ", "aʊ")


def split_layer2_phoneme(phoneme: str, expected_len: int) -> list[str] | None:
    compact = "".join(str(phoneme).split())
    if not compact:
        return None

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

    if expected_len > 0 and len(units) != expected_len:
        return None
    return units


def load_crf_dataset(path: str) -> list[dict]:
    valid = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            bi_raw = (r.get("manual_bi_final") or "").strip().upper()
            phoneme = (r.get("layer2_phoneme") or "").strip()
            token = (r.get("token") or "").strip()

            if not bi_raw or not phoneme:
                continue

            bi_tags = list(bi_raw)
            if any(tag not in {"B", "I"} for tag in bi_tags):
                continue

            units = split_layer2_phoneme(phoneme, expected_len=len(bi_tags))
            if units is None:
                continue

            onc_tags = bi_to_onc_labels(units, bi_tags)
            x_feats, morph_bounds = extract_crf_unit_features(units, token=token)
            valid.append({
                "token": token,
                "units": units,
                "x_feats": x_feats,
                "morph_bounds": morph_bounds,
                "y_onc": onc_tags,
                "y_bi": bi_tags,
            })
    return valid


dataset = load_crf_dataset(TRAIN_CRF_DATA_PATH)
print(f"[INFO] Total urutan kata valid dimuat: {len(dataset)}")

# Split 80:20 (jika dataset memiliki 'pantun_id', gunakan GroupShuffleSplit agar bebas leakage)
train_data, val_data = train_test_split(dataset, test_size=0.2, random_state=42)
train_data = augment_crf_onc_train_data(train_data, stemmer=_id_stemmer, multiplier=10, seed=42)

X_train = [d["x_feats"] for d in train_data]
y_train = [d["y_onc"] for d in train_data]
X_val = [d["x_feats"] for d in val_data]
y_val = [d["y_onc"] for d in val_data]

# 5. Latih Model CRF 6-State
crf_onc = sklearn_crfsuite.CRF(
    algorithm="lbfgs",
    c1=0.1,
    c2=0.1,
    max_iterations=200,
    all_possible_transitions=True,
)
crf_onc.fit(X_train, y_train)

# 6. Evaluasi Unconstrained vs. Phonotactic-FSA Constrained Viterbi
y_pred_unconstrained = crf_onc.predict(X_val)
print("\n[EVAL] Unconstrained CRF (6-State O1..C2):")
print(classification_report(
    [lbl for seq in y_val for lbl in seq],
    [lbl for seq in y_pred_unconstrained for lbl in seq],
    digits=4,
    zero_division=0,
))

# Jika fungsi constrained_viterbi_syllabify sudah didefinisikan di notebook:
if callable(globals().get("constrained_viterbi_syllabify")):
    exact_unconstrained, exact_fsa = 0, 0
    for d, pred_unc in zip(val_data, y_pred_unconstrained):
        if pred_unc == d["y_onc"]:
            exact_unconstrained += 1
        res_fsa = constrained_viterbi_syllabify(crf_onc, d["units"], d["x_feats"], d["morph_bounds"])
        if res_fsa["onc_tags"] == d["y_onc"]:
            exact_fsa += 1
    total_v = len(val_data)
    print(f"Word Exact Match (Unconstrained CRF) : {exact_unconstrained}/{total_v} ({exact_unconstrained/total_v*100:.2f}%)")
    print(f"Word Exact Match (FSA-Constrained)   : {exact_fsa}/{total_v} ({exact_fsa/total_v*100:.2f}%)")

# 7. Simpan Model ke Google Drive
os.makedirs(os.path.dirname(SAVE_CRF_ONC_PATH), exist_ok=True)
joblib.dump(crf_onc, SAVE_CRF_ONC_PATH)
print(f"\n[SAVED] Model CRF 6-state tersimpan di: {SAVE_CRF_ONC_PATH}")