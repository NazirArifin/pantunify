import csv
import json
import re

CSV_PATH = "data/article5/pantun_200_golden_final.csv"
JSON_IN_PATH = "data/article5/pantun_200_bio.json"
JSON_OUT_PATH = "data/article5/pantun_200_golden_lines.json"


def norm_chars(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]", "", text.lower())


def load_json_records(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if raw.startswith("["):
        return json.loads(raw)
    records = []
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("{"):
            records.append(json.loads(line))
    return records


def main():
    with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))

    json_records = load_json_records(JSON_IN_PATH)
    assert len(csv_rows) == len(json_records), (
        f"Jumlah baris CSV ({len(csv_rows)}) != JSON ({len(json_records)})"
    )

    output_records = []
    mismatch_ids = []

    for idx, (row, rec) in enumerate(zip(csv_rows, json_records), start=1):
        pantun_id = row.get("id") or row.get("d") or idx
        raw_text = str(row["text_pantun"]).replace("\\n", "\n").strip()
        raw_lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

        tokens = rec["tokens"]
        tags = rec["ner_tags"]

        tok_idx = 0
        line_entries = []
        failed = False

        for line_no, line_text in enumerate(raw_lines, start=1):
            target_chars = norm_chars(line_text)
            acc_chars = ""
            line_tokens = []
            line_tags = []

            while tok_idx < len(tokens) and len(acc_chars) < len(target_chars):
                tok = tokens[tok_idx]
                tag = tags[tok_idx]
                line_tokens.append(tok)
                line_tags.append(tag)
                acc_chars += norm_chars(tok)
                tok_idx += 1

            if acc_chars != target_chars:
                failed = True
                break

            line_entries.append({
                "line_no": line_no,
                "tokens": line_tokens,
                "ner_tags": line_tags,
            })

        if failed or tok_idx != len(tokens):
            mismatch_ids.append((pantun_id, raw_lines, tokens))
            # Fallback: simpan sebagai 1 blok jika gagal selaras otomatis
            output_records.append({
                "pantun_id": pantun_id,
                "lines": [{"line_no": 1, "tokens": tokens, "ner_tags": tags}],
            })
        else:
            output_records.append({
                "pantun_id": pantun_id,
                "lines": line_entries,
            })

    with open(JSON_OUT_PATH, "w", encoding="utf-8") as f:
        for item in output_records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Selesai: {len(output_records)} pantun disimpan ke {JSON_OUT_PATH}")
    print(f"Perlu cek manual (jika ada verbalisasi angka/simbol): {len(mismatch_ids)}")
    for mid, rlines, toks in mismatch_ids[:5]:
        print(f"  - ID {mid}: CSV={rlines} | JSON={toks}")


if __name__ == "__main__":
    main()