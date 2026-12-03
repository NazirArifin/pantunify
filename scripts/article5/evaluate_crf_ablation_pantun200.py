import argparse
import csv
import json
import re
from dataclasses import dataclass
from statistics import mean

import joblib
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

from crf_onc_features import extract_crf_unit_features, split_layer2_phoneme
from phonotactic_fsa_decoder import PhonotacticFSADecoder, extract_rhyme_tail

ARPABET_TO_IPA = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "B": "b", "CH": "tʃ", "D": "d", "DH": "ð", "EH": "ɛ", "ER": "ɝ",
    "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i",
    "JH": "dʒ", "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ŋ",
    "OW": "oʊ", "OY": "ɔɪ", "P": "p", "R": "r", "S": "s", "SH": "ʃ",
    "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}


@dataclass
class PredictedPantun:
    pantun_id: int
    syllable_counts: list[int]
    rhymes: list[str]
    rhyme_scheme: str


def _build_g2p_eng():
    from g2p_en import G2p
    return G2p()


def _build_g2p_id():
    for module_name, cls_name in [("g2p_id", "G2P"), ("g2p_id.g2p", "G2P"), ("g2p_id", "G2p")]:
        try:
            mod = __import__(module_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                return cls()
        except ImportError:
            continue
    raise RuntimeError("Paket g2p-id belum terpasang.")


def arpa_to_ipa(arpa_tokens: list[str]) -> str:
    ipa = []
    for t in arpa_tokens:
        tok = re.sub(r"\d", "", str(t).strip().upper())
        if not tok:
            continue
        mapped = ARPABET_TO_IPA.get(tok)
        if mapped is None:
            if re.fullmatch(r"[A-Z]+", tok):
                continue
            mapped = str(t).lower()
        ipa.append(mapped)
    return "".join(ipa)


def build_phoneme_units(token: str, ner_tag: str, g2p_id_model, g2p_eng_model) -> list[str]:
    clean_tok = re.sub(r"[^a-zA-Z0-9'-]", "", str(token)).strip()
    if not clean_tok:
        return []
    if "ASG" in str(ner_tag).upper():
        phoneme = arpa_to_ipa(g2p_eng_model(clean_tok))
    else:
        out = None
        for method in ("convert", "transcribe", "__call__"):
            fn = getattr(g2p_id_model, method, None)
            if callable(fn):
                out = fn(clean_tok) if method != "__call__" else g2p_id_model(clean_tok)
                break
        phoneme = "".join(out.split()) if isinstance(out, str) else "".join(str(x) for x in out)
    return split_layer2_phoneme(phoneme)


def build_rhyme_scheme(rhymes: list[str]) -> str:
    mapper, next_char, out = {}, ord("a"), []
    for r in rhymes:
        if r not in mapper:
            mapper[r] = chr(next_char)
            next_char += 1
        out.append(mapper[r])
    return "-".join(out)


def load_golden_csv(path: str) -> dict[int, dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return {int(row["no"]): row for row in csv.DictReader(f)}


def load_lines_json(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if raw.startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip().startswith("{")]


def predict_pantun(
    rec: dict,
    decoder: PhonotacticFSADecoder,
    use_constraints: bool,
    g2p_id_model,
    g2p_eng_model,
    stemmer,
) -> PredictedPantun:
    line_syl_counts, line_rhymes = [], []

    for line in rec["lines"]:
        line_syl = 0
        last_word_syllables = []
        for token, ner_tag in zip(line["tokens"], line["ner_tags"]):
            units = build_phoneme_units(token, ner_tag, g2p_id_model, g2p_eng_model)
            if not units:
                continue
            feats, morph_bounds = extract_crf_unit_features(units, token=token, stemmer=stemmer)
            res = decoder.syllabify(
                units=units,
                x_feats=feats,
                morph_boundaries=morph_bounds,
                token=token,
                use_constraints=use_constraints,
            )
            line_syl += res["syllable_count"]
            last_word_syllables = res["syllables"]

        line_syl_counts.append(line_syl)
        last_syl = last_word_syllables[-1] if last_word_syllables else ""
        line_rhymes.append(extract_rhyme_tail(last_syl))

    return PredictedPantun(
        pantun_id=int(rec["pantun_id"]),
        syllable_counts=line_syl_counts,
        rhymes=line_rhymes,
        rhyme_scheme=build_rhyme_scheme(line_rhymes),
    )


def evaluate(preds: list[PredictedPantun], golden: dict[int, dict]) -> dict:
    abs_errors, exact_lines, total_lines = [], 0, 0
    exact_rhymes, total_rhymes, exact_schemes, total_bait = 0, 0, 0, 0

    for p in preds:
        row = golden.get(p.pantun_id)
        if row is None:
            continue
        total_bait += 1

        gold_syl = [int(row[f"golden_silabel_b{i}"]) for i in range(1, 5)]
        gold_rhyme = [row[f"golden_rima_b{i}"] for i in range(1, 5)]

        for ps, gs in zip(p.syllable_counts, gold_syl):
            abs_errors.append(abs(ps - gs))
            exact_lines += int(ps == gs)
            total_lines += 1

        for pr, gr in zip(p.rhymes, gold_rhyme):
            exact_rhymes += int(pr == gr)
            total_rhymes += 1
        exact_schemes += int(p.rhyme_scheme == row["golden_skema_rima"])

    return {
        "pantun_evaluated": total_bait,
        "line_count": total_lines,
        "line_syllable_exact_match": (exact_lines / total_lines) if total_lines else 0.0,
        "line_syllable_mae": mean(abs_errors) if abs_errors else 0.0,
        "line_rhyme_exact_match": (exact_rhymes / total_rhymes) if total_rhymes else 0.0,
        "rhyme_scheme_accuracy": (exact_schemes / total_bait) if total_bait else 0.0,
    }


def log_mode_differences(
    unconstrained_preds: list[PredictedPantun],
    constrained_preds: list[PredictedPantun],
    lines_data: list[dict],
    golden: dict[int, dict],
) -> None:
    constrained_by_id = {p.pantun_id: p for p in constrained_preds}
    lines_by_id = {int(rec["pantun_id"]): rec for rec in lines_data}
    total_diff_lines, total_diff_pantun = 0, 0

    print("\n[DIFF] Baris yang berbeda antara unconstrained vs fsa_constrained:")
    for unc in unconstrained_preds:
        con = constrained_by_id.get(unc.pantun_id)
        if con is None:
            continue
        per_pantun_logged = False
        lines = lines_by_id.get(unc.pantun_id, {}).get("lines", [])
        gold = golden.get(unc.pantun_id, {})

        for i in range(min(len(unc.syllable_counts), len(con.syllable_counts))):
            if unc.syllable_counts[i] == con.syllable_counts[i] and unc.rhymes[i] == con.rhymes[i]:
                continue
            if not per_pantun_logged:
                total_diff_pantun += 1
                print(f"\n  Pantun #{unc.pantun_id}:")
                per_pantun_logged = True
            total_diff_lines += 1
            line_text = " ".join(lines[i].get("tokens", [])) if i < len(lines) else ""
            print(f"    - Baris {i + 1}: {line_text}")
            print(f"      unconstrained  -> silabel={unc.syllable_counts[i]}, rima={unc.rhymes[i]}")
            print(f"      fsa_constrained-> silabel={con.syllable_counts[i]}, rima={con.rhymes[i]}")
            print(f"      golden         -> silabel={gold.get(f'golden_silabel_b{i+1}', '-')}, rima={gold.get(f'golden_rima_b{i+1}', '-')}")

    if total_diff_lines == 0:
        print("  (Tidak ada perbedaan prediksi baris.)")
    else:
        print(f"\n[DIFF] Total pantun berbeda: {total_diff_pantun} | total baris berbeda: {total_diff_lines}")


def main():
    parser = argparse.ArgumentParser(description="Evaluasi ablasi Unconstrained vs FSA-Constrained CRF.")
    parser.add_argument("--crf-model", default="data/article5/crf_layer3_onc_fsa.joblib")
    parser.add_argument("--golden-csv", default="data/article5/pantun_200_golden_final.csv")
    parser.add_argument("--lines-json", default="data/article5/pantun_200_golden_lines.json")
    parser.add_argument("--output-json", default="data/article5/crf_ablation_pantun200_metrics.json")
    args = parser.parse_args()

    crf_model = joblib.load(args.crf_model)
    decoder = PhonotacticFSADecoder(crf_model)
    golden = load_golden_csv(args.golden_csv)
    lines_data = load_lines_json(args.lines_json)
    g2p_id_model = _build_g2p_id()
    g2p_eng_model = _build_g2p_eng()
    stemmer = StemmerFactory().create_stemmer()

    unconstrained_preds = [
        predict_pantun(rec, decoder, False, g2p_id_model, g2p_eng_model, stemmer)
        for rec in lines_data
    ]
    constrained_preds = [
        predict_pantun(rec, decoder, True, g2p_id_model, g2p_eng_model, stemmer)
        for rec in lines_data
    ]

    log_mode_differences(unconstrained_preds, constrained_preds, lines_data, golden)

    result = {
        "unconstrained": evaluate(unconstrained_preds, golden),
        "fsa_constrained": evaluate(constrained_preds, golden),
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n[SAVED] {args.output_json}")


if __name__ == "__main__":
    main()