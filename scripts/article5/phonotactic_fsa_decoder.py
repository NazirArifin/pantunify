import numpy as np
from crf_onc_features import is_vowel_unit, split_layer2_phoneme

STATES = ["O1", "O2", "N1", "N2", "C1", "C2"]
STATE2IDX = {s: i for i, s in enumerate(STATES)}
IDX2STATE = {i: s for i, s in enumerate(STATES)}
NUM_STATES = len(STATES)

ID_VALID_ONSET_CLUSTERS = {
    "pr", "pl", "br", "bl", "tr", "dr", "kr", "kl", "gr", "gl",
    "fr", "fl", "sr", "sl", "sw", "kw", "sp", "st", "sk", "dʒ", "tʃ"
}
ID_VALID_TRI_ONSETS = {"str", "skr", "spr", "spl"}

ALLOWED_DIPHTHONGS = {
    # /ai/
    ("a", "i"), ("a", "ɪ"), ("ɑ", "i"), ("ɑ", "ɪ"),
    # /au/
    ("a", "u"), ("a", "ʊ"), ("ɑ", "u"), ("ɑ", "ʊ"),
    # /oi/
    ("o", "i"), ("o", "ɪ"), ("ɔ", "i"), ("ɔ", "ɪ"),
    # /ei/ (EYD V: survei, geiser)
    ("e", "i"), ("e", "ɪ"), ("ə", "i"), ("ə", "ɪ"), ("ɛ", "i"), ("ɛ", "ɪ"),
    # /eu/ (Serapan nusantara: teuku, peuyeum, geulis)
    ("ə", "u"), ("ə", "ʊ"), ("e", "u"), ("e", "ʊ"), ("ɛ", "u"), ("ɛ", "ʊ"),
}


class PhonotacticFSADecoder:
    """Dekoder Viterbi untuk model CRF 6-State (O1..C2) dengan kendala DFA fonotaktik Indonesia."""

    def __init__(self, crf_model):
        self.crf_model = crf_model
        self.state_weights = crf_model.state_features_
        self.trans_weights = crf_model.transition_features_

        self.trans_crf = np.zeros((NUM_STATES, NUM_STATES), dtype=np.float64)
        for (y_prev, y_curr), w in self.trans_weights.items():
            if y_prev in STATE2IDX and y_curr in STATE2IDX:
                self.trans_crf[STATE2IDX[y_prev], STATE2IDX[y_curr]] = w

    def _build_dfa_masks(
        self,
        units: list[str],
        morph_boundaries: list[int],
        token: str = "",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_len = len(units)
        neg_inf = -1e9
        is_v = [is_vowel_unit(u) for u in units]

        emit_mask = np.full((t_len, NUM_STATES), neg_inf, dtype=np.float64)
        for t in range(t_len):
            if is_v[t]:
                emit_mask[t, STATE2IDX["N1"]] = 0.0
                emit_mask[t, STATE2IDX["N2"]] = 0.0
            else:
                emit_mask[t, STATE2IDX["O1"]] = 0.0
                emit_mask[t, STATE2IDX["O2"]] = 0.0
                emit_mask[t, STATE2IDX["C1"]] = 0.0
                emit_mask[t, STATE2IDX["C2"]] = 0.0

        init_mask = np.full(NUM_STATES, neg_inf, dtype=np.float64)
        init_mask[STATE2IDX["O1"]] = 0.0
        init_mask[STATE2IDX["N1"]] = 0.0

        trans_mask = np.full((t_len, NUM_STATES, NUM_STATES), neg_inf, dtype=np.float64)
        o1, o2, n1, n2, c1, c2 = [STATE2IDX[s] for s in STATES]
        tok_lower = token.lower()

        for t in range(1, t_len):
            u_prev, u_curr = units[t - 1].lower(), units[t].lower()
            is_bound = morph_boundaries[t] == 1

            # 1. Onset -> Nukleus atau kluster onset legal
            trans_mask[t, o1, n1] = 0.0
            trans_mask[t, o2, n1] = 0.0
            if (not is_v[t - 1]) and (not is_v[t]) and (not is_bound):
                if (u_prev + u_curr) in ID_VALID_ONSET_CLUSTERS:
                    trans_mask[t, o1, o2] = 0.0

            if t >= 2 and (not is_v[t - 2]) and (not is_v[t - 1]) and (not is_v[t]) and (not is_bound):
                if (units[t - 2].lower() + u_prev + u_curr) in ID_VALID_TRI_ONSETS:
                    trans_mask[t, o2, o2] = 0.0

            # 2. Nukleus Utama -> Koda, Suku Baru, atau Diftong (N2)
            trans_mask[t, n1, c1] = 0.0
            trans_mask[t, n1, o1] = 0.0
            trans_mask[t, n1, n1] = 0.0
            if is_v[t - 1] and is_v[t] and (not is_bound):
                is_std_diphthong = (u_prev, u_curr) in ALLOWED_DIPHTHONGS
                # Alofon g2p-id untuk diftong ortografis 'au' (mis. merantau, jikalau -> a + o)
                is_g2p_au_allophone = (
                    (u_prev, u_curr) in {("a", "o"), ("ɑ", "o"), ("a", "ɔ"), ("ɑ", "ɔ")}
                    and "au" in tok_lower
                )
                if is_std_diphthong or is_g2p_au_allophone:
                    trans_mask[t, n1, n2] = 0.0

            # 3. Nukleus Diftong (N2) -> Koda atau Suku Baru
            trans_mask[t, n2, c1] = 0.0
            trans_mask[t, n2, o1] = 0.0
            trans_mask[t, n2, n1] = 0.0

            # 4. Koda 1 & Koda 2
            trans_mask[t, c1, c2] = 0.0
            trans_mask[t, c1, o1] = 0.0
            trans_mask[t, c1, n1] = 0.0

            trans_mask[t, c2, o1] = 0.0
            trans_mask[t, c2, n1] = 0.0

        return init_mask, trans_mask, emit_mask

    def decode_onc(
        self,
        units: list[str],
        x_feats: list[dict],
        morph_boundaries: list[int],
        token: str = "",
        use_constraints: bool = True,
    ) -> list[str]:
        t_len = len(units)
        if t_len == 0:
            return []

        if not use_constraints:
            return self.crf_model.predict_single(x_feats)

        # Fallback aman untuk token nirvokal yang belum diekspansi
        if not any(is_vowel_unit(u) for u in units):
            return ["O1"] + ["C1"] * (t_len - 1)

        emit_crf = np.zeros((t_len, NUM_STATES), dtype=np.float64)
        for t, feat_dict in enumerate(x_feats):
            for fname, fval in feat_dict.items():
                key = f"{fname}:{fval}" if isinstance(fval, (str, bool)) else fname
                weight_mult = 1.0 if isinstance(fval, (str, bool)) else float(fval)
                for y_name, y_idx in STATE2IDX.items():
                    w = self.state_weights.get((key, y_name), 0.0)
                    if w != 0.0:
                        emit_crf[t, y_idx] += w * weight_mult

        init_mask, trans_mask, emit_mask = self._build_dfa_masks(units, morph_boundaries, token=token)
        neg_inf = -1e9
        dp = np.full((t_len, NUM_STATES), neg_inf, dtype=np.float64)
        backptr = np.zeros((t_len, NUM_STATES), dtype=np.int32)

        dp[0] = init_mask + emit_mask[0] + emit_crf[0]
        for t in range(1, t_len):
            scores = dp[t - 1][:, None] + self.trans_crf + trans_mask[t]
            best_prev = np.argmax(scores, axis=0)
            dp[t] = scores[best_prev, np.arange(NUM_STATES)] + emit_mask[t] + emit_crf[t]
            backptr[t] = best_prev

        accept_mask = np.full(NUM_STATES, neg_inf, dtype=np.float64)
        for acc_state in ("N1", "N2", "C1", "C2"):
            accept_mask[STATE2IDX[acc_state]] = 0.0

        best_last = int(np.argmax(dp[t_len - 1] + accept_mask))
        best_path = [0] * t_len
        best_path[t_len - 1] = best_last
        for t in range(t_len - 1, 0, -1):
            best_path[t - 1] = int(backptr[t, best_path[t]])

        return [IDX2STATE[idx] for idx in best_path]

    def syllabify(
        self,
        units: list[str],
        x_feats: list[dict],
        morph_boundaries: list[int],
        token: str = "",
        use_constraints: bool = True,
    ) -> dict:
        onc_tags = self.decode_onc(
            units=units,
            x_feats=x_feats,
            morph_boundaries=morph_boundaries,
            token=token,
            use_constraints=use_constraints,
        )
        syllables = onc_tags_to_syllables(units, onc_tags)
        bi_pattern = onc_tags_to_bi_string(onc_tags)
        return {
            "syllables": syllables,
            "syllable_count": len(syllables),
            "onc_tags": onc_tags,
            "bi_pattern": bi_pattern,
        }


def onc_tags_to_syllables(units: list[str], onc_tags: list[str]) -> list[str]:
    if not units:
        return []
    syllables = []
    current = []
    for i, (u, tag) in enumerate(zip(units, onc_tags)):
        prev_tag = onc_tags[i - 1] if i > 0 else None
        starts_new_syl = (
            i == 0
            or tag == "O1"
            or (tag == "N1" and prev_tag not in {"O1", "O2"})
        )
        if starts_new_syl:
            if current:
                syllables.append("".join(current))
            current = [u]
        else:
            current.append(u)
    if current:
        syllables.append("".join(current))
    return syllables


def onc_tags_to_bi_string(onc_tags: list[str]) -> str:
    if not onc_tags:
        return ""
    bi = []
    for i, tag in enumerate(onc_tags):
        prev_tag = onc_tags[i - 1] if i > 0 else None
        if i == 0 or tag == "O1" or (tag == "N1" and prev_tag not in {"O1", "O2"}):
            bi.append("B")
        else:
            bi.append("I")
    return "".join(bi)


def extract_rhyme_tail(last_syllable: str) -> str:
    if not last_syllable:
        return ""
    units = split_layer2_phoneme(last_syllable)
    v_idx = next((i for i, u in enumerate(units) if is_vowel_unit(u)), 0)
    tail = "".join(units[v_idx:]).lower().strip()

    ipa_to_orth = [
        ("aɪ", "ai"), ("aʊ", "au"), ("ɔɪ", "oi"), ("eɪ", "ei"), ("oʊ", "ou"),
        ("ŋ", "ng"), ("ɲ", "ny"), ("ʃ", "sy"), ("tʃ", "c"), ("dʒ", "j"), ("ʔ", "k"),
        ("ə", "e"), ("ɛ", "e"), ("ɪ", "i"), ("ʊ", "u"), ("ɔ", "o"), ("ɑ", "a"),
        ("æ", "a"), ("ʌ", "a"), ("ɝ", "er"),
    ]
    for src, dst in ipa_to_orth:
        tail = tail.replace(src, dst)
    return tail