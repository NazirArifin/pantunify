import argparse
import csv
import json
import os
import random
import re
from datetime import datetime

import nltk
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nltk.corpus import cmudict
from safetensors.torch import load_file, save_file
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


LABEL2ID = {"O": 0, "ASG": 1, "SKT": 2, "NONSTD": 3}
DEFAULT_COST_MATRIX = [
    # Pred:  O    ASG   SKT  NONSTD
    [       0.0,  1.2,  1.0,  0.4],  # Target: O
    [       2.5,  0.0,  1.5,  1.0],  # Target: ASG    (ASG->O dihukum berat agar tidak masuk G2P ID)
    [       3.5,  1.5,  0.0,  2.0],  # Target: SKT    (SKT->O/NONSTD dihukum lebih berat)
    [       2.0,  1.0,  1.5,  0.0],  # Target: NONSTD
]
BIO_TO_4CLASS = {
    "O": "O",
    "B-ASG": "ASG",
    "I-ASG": "ASG",
    "B-SKT": "SKT",
    "I-SKT": "SKT",
    "B-DSM": "NONSTD",
    "I-DSM": "NONSTD",
    "B-TYP": "NONSTD",
    "I-TYP": "NONSTD",
}

nltk.download("cmudict", quiet=True)
CMU_WORDS = set(cmudict.words())
ID_STEMMER = StemmerFactory().create_stemmer()
VOWELS = set("aiueoAIUEO")
COMMON_ID_ABBR = [
    "ktp", "stnk", "bpkb", "kk", "npwp", "bpjs", "atm", "otp",
    "php", "pdkt", "clbk", "ldr", "cod", "dp", "tf", "dm", "vc",
    "dpr", "mpr", "kpk", "tni", "pns", "asn", "bumn", "umkm", "rt", "rw",
    "pln", "pdam", "bbm", "lpg", "spbu", "krl", "mrt", "lrt",
    "sd", "smp", "sma", "smk", "ipk", "sks", "kkn", "pkl", "uts", "uas",
    "tv", "hp", "ac", "wc", "usb", "pc", "cpu", "ssd", "ig", "wa", "fb",
    "rs", "igd", "icu", "ugd", "kb", "tbc", "dbd",
    "kg", "km", "cm", "mm", "gr", "ml", "cc", "rp", "pp", "ppkm", "psbb", "wfh", "wfo",
    "ceo", "hrd", "it", "cs", "pr", "mc", "dj", "vip", "vvip", "nkri", "pbb",
]


def load_indonesian_root_words() -> set[str]:
    import Sastrawi

    dict_path = os.path.join(os.path.dirname(Sastrawi.__file__), "Stemmer", "data", "kata-dasar.txt")
    if not os.path.exists(dict_path):
        return set()
    with open(dict_path, "r", encoding="utf-8") as f:
        return {line.strip().lower() for line in f if line.strip()}


ID_ROOT_WORDS = load_indonesian_root_words()


import copy
import random

def _corrupt_word_once(word: str, rng: random.Random) -> str | None:
    """Buat 1 typo ringan di tengah kata sambil menjaga huruf awal & akhir."""
    w = word.lower()
    if len(w) < 6 or not w.isalpha():
        return None

    op = rng.choice(["delete", "swap"])
    if op == "delete":
        idx = rng.randint(1, len(w) - 2)
        cand = w[:idx] + w[idx + 1 :]
    else:
        idx = rng.randint(1, len(w) - 3)
        cand = w[:idx] + w[idx + 1] + w[idx] + w[idx + 2 :]

    # Gunakan ID_ROOT_WORDS yang sudah didefinisikan di train_hybrid_all_in_one.py
    if cand == w or cand in ID_ROOT_WORDS or ID_STEMMER.stem(cand) in ID_ROOT_WORDS:
        return None

    return cand


def augment_synthetic_nonstd(
    train_records: list[dict],
    aug_ratio: float = 0.25,
    seed: int = 42,
) -> list[dict]:
    """
    Menyisipkan 1 token synthetic typo berlabel LABEL2ID['NONSTD'] pada sebagian
    sampel train_records yang sudah berbentuk {'tokens': [...], 'labels': [...]}.
    """
    rng = random.Random(seed)
    augmented = list(train_records)
    o_id = LABEL2ID["O"]
    nonstd_id = LABEL2ID["NONSTD"]

    for record in train_records:
        if rng.random() > aug_ratio:
            continue

        tokens = record["tokens"]
        labels = record["labels"]

        # Cari kandidat token baku (label == LABEL2ID['O']), panjang >= 6, dan bukan nama diri
        cand_indices = [
            i
            for i, (tok, lbl) in enumerate(zip(tokens, labels))
            if lbl == o_id
            and len(tok) >= 6
            and tok.isalpha()
            and not tok.istitle()
            and ID_STEMMER.stem(tok.lower()) in ID_ROOT_WORDS
        ]
    
        if not cand_indices:
            continue

        target_idx = rng.choice(cand_indices)
        corrupted = _corrupt_word_once(tokens[target_idx], rng)
        if not corrupted:
            continue

        new_record = copy.deepcopy(record)
        new_record["tokens"][target_idx] = corrupted
        new_record["labels"][target_idx] = nonstd_id
        augmented.append(new_record)

    return augmented

class CostSensitiveFocalLoss(nn.Module):
    """
    Kombinasi Focal Loss (dengan pt murni) dan Matriks Penalti Pasangan Kelas (4x4).
    Urutan kelas: 0=O, 1=ASG, 2=SKT, 3=NONSTD.
    """
    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        cost_matrix: torch.Tensor | None = None,
        gamma: float = 2.0,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.class_weights = class_weights
        self.cost_matrix = cost_matrix
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_flat = logits.view(-1, logits.size(-1))
        targets_flat = targets.view(-1)

        valid_mask = targets_flat != self.ignore_index
        if valid_mask.sum() == 0:
            return logits.new_tensor(0.0)

        logits_valid = logits_flat[valid_mask]
        targets_valid = targets_flat[valid_mask]

        # 1. Hitung probabilitas murni (pt) tanpa terdistorsi bobot kelas
        ce_raw = F.cross_entropy(logits_valid, targets_valid, reduction="none")
        pt = torch.exp(-ce_raw)
        focal_factor = (1.0 - pt) ** self.gamma

        # 2. Terapkan bobot dasar per kelas target
        ce_weighted = F.cross_entropy(
            logits_valid,
            targets_valid,
            weight=self.class_weights,
            reduction="none",
        )
        loss = focal_factor * ce_weighted

        # 3. Terapkan penalti berbasis matriks biaya (target -> prediksi)
        if self.cost_matrix is not None:
            probs = F.softmax(logits_valid, dim=-1)
            # Ambil baris biaya sesuai label asli: shape (N, num_classes)
            target_costs = self.cost_matrix[targets_valid]
            # Ekspektasi penalti kesalahan berdasarkan distribusi probabilitas prediksi
            expected_penalty = (probs * target_costs).sum(dim=-1)
            loss = loss * (1.0 + expected_penalty)

        return loss.mean()


class CharCNN(nn.Module):
    def __init__(self, char_vocab_size, char_emb_dim=32, out_channels=128):
        super().__init__()
        self.embedding = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=0)
        self.conv2 = nn.Conv1d(char_emb_dim, out_channels // 2, kernel_size=2, padding=1)
        self.conv3 = nn.Conv1d(char_emb_dim, out_channels // 2, kernel_size=3, padding=1)
        self.proj = nn.Linear(out_channels, out_channels)

    def forward(self, char_ids):
        bsz, words, word_len = char_ids.shape
        x = char_ids.view(bsz * words, word_len)
        x = self.embedding(x).transpose(1, 2)
        c2 = F.relu(self.conv2(x)).max(dim=-1)[0]
        c3 = F.relu(self.conv3(x)).max(dim=-1)[0]
        feat = torch.cat([c2, c3], dim=-1)
        feat = F.relu(self.proj(feat))
        return feat.view(bsz, words, -1)


class HybridPantunWordClassifier(nn.Module):
    def __init__(self, bert_model_name, char_vocab_size, num_explicit_feats=9, num_labels=4):
        super().__init__()
        self.bert_model_name = bert_model_name
        self.char_vocab_size = char_vocab_size
        self.num_explicit_feats = num_explicit_feats
        self.num_labels = num_labels

        self.bert = AutoModel.from_pretrained(bert_model_name)
        bert_dim = self.bert.config.hidden_size
        char_dim = 128

        self.char_cnn = CharCNN(char_vocab_size, char_emb_dim=32, out_channels=char_dim)
        self.explicit_proj = nn.Sequential(nn.Linear(num_explicit_feats, 32), nn.ReLU())

        total_dim = bert_dim + char_dim + 32
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(total_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_labels),
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        word_subword_map,
        char_ids,
        explicit_feats,
        labels=None,
        loss_fn=None,
    ):
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        bsz, words = word_subword_map.shape
        batch_idx = torch.arange(bsz, device=input_ids.device).unsqueeze(1).expand(bsz, words)
        word_bert_feats = bert_out[batch_idx, word_subword_map]
        word_char_feats = self.char_cnn(char_ids)
        word_exp_feats = self.explicit_proj(explicit_feats)
        combined = torch.cat([word_bert_feats, word_char_feats, word_exp_feats], dim=-1)
        logits = self.classifier(combined)

        loss = None
        if labels is not None and loss_fn is not None:
            loss = loss_fn(logits, labels)
        return {"loss": loss, "logits": logits}

    def save_pretrained(self, save_directory: str, tokenizer, char_vocab: "CharVocab", extra_meta: dict | None = None):
        os.makedirs(save_directory, exist_ok=True)
        # 1. Simpan bobot dalam format safetensors (kontigu agar aman dari shared tensor)
        state_dict = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(state_dict, os.path.join(save_directory, "model.safetensors"))

        # 2. Simpan config arsitektur & metadata
        config_data = {
            "bert_model_name": self.bert_model_name,
            "char_vocab_size": self.char_vocab_size,
            "num_explicit_feats": self.num_explicit_feats,
            "num_labels": self.num_labels,
            "id2label": {"0": "O", "1": "ASG", "2": "SKT", "3": "NONSTD"},
            "label2id": {"O": 0, "ASG": 1, "SKT": 2, "NONSTD": 3},
            **(extra_meta or {}),
        }
        with open(os.path.join(save_directory, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config_data, f, ensure_ascii=False, indent=2)

        # 3. Simpan char_vocab & tokenizer dalam folder yang sama
        with open(os.path.join(save_directory, "char_vocab.json"), "w", encoding="utf-8") as f:
            json.dump(char_vocab.char2idx, f, ensure_ascii=False, indent=2)
        tokenizer.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(cls, save_directory: str, device: str | torch.device = "cpu"):
        with open(os.path.join(save_directory, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)

        model = cls(
            bert_model_name=cfg["bert_model_name"],
            char_vocab_size=cfg["char_vocab_size"],
            num_explicit_feats=cfg["num_explicit_feats"],
            num_labels=cfg["num_labels"],
        )
        state_dict = load_file(os.path.join(save_directory, "model.safetensors"), device="cpu")
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()

        tokenizer = AutoTokenizer.from_pretrained(save_directory)
        with open(os.path.join(save_directory, "char_vocab.json"), "r", encoding="utf-8") as f:
            char2idx = json.load(f)

        return model, tokenizer, char2idx, cfg


def extract_word_explicit_features(token: str, slang_set: set[str], word_idx: int = 0) -> list[float]:
    raw = str(token).strip()
    alpha = "".join(ch for ch in raw if ch.isalpha())
    n = len(alpha)
    if n == 0:
        return [0.0] * 9

    lower = alpha.lower()
    lemma = ID_STEMMER.stem(lower)
    vowel_count = sum(1 for ch in alpha if ch in VOWELS)
    vowel_ratio = vowel_count / n
    is_all_upper = 1.0 if (alpha.isupper() and n >= 2) else 0.0
    is_short_no_vowel = 1.0 if (n <= 4 and vowel_count == 0) else 0.0
    has_repeated_char = 1.0 if re.search(r"(.)\1{2,}", lower) else 0.0
    has_foreign_cluster = 1.0 if re.search(
        r"(th|sh|ch|ph|wh|oo|ee|qu|x|tion|sion|ment|ness|able|ible|ful|less|ing$|ed$|ly$|ure$|ine$|dy$|ple$)",
        lower,
    ) else 0.0
    in_cmu = 1.0 if (n >= 3 and lower in CMU_WORDS and lemma not in ID_ROOT_WORDS) else 0.0
    in_id_or_slang = 1.0 if (lemma in ID_ROOT_WORDS or lower in slang_set) else 0.0
    norm_len = min(n, 15) / 15.0
    is_midline_title = 1.0 if (word_idx > 0 and alpha.istitle()) else 0.0

    return [
        vowel_ratio,
        is_all_upper,
        is_short_no_vowel,
        has_repeated_char,
        has_foreign_cluster,
        in_cmu,
        in_id_or_slang,
        norm_len,
        is_midline_title,
    ]


def load_and_convert_json_dataset(json_path: str) -> list[dict]:
    converted_pantuns = []
    skipped = 0
    with open(json_path, "r", encoding="utf-8") as f:
        raw_text = f.read().strip()

    items = json.loads(raw_text) if raw_text.startswith("[") else [
        json.loads(line) for line in raw_text.splitlines() if line.strip().startswith("{")
    ]

    for item in items:
        lines_data = item.get("lines")
        # Kompatibel mundur jika JSON masih format lama (flat tokens)
        if not lines_data and "tokens" in item:
            lines_data = [{"tokens": item["tokens"], "ner_tags": item["ner_tags"]}]

        if not lines_data:
            skipped += 1
            continue

        converted_lines = []
        all_labels_in_pantun = []
        valid_pantun = True

        for ln in lines_data:
            tokens = ln.get("tokens", [])
            ner_tags = ln.get("ner_tags", [])
            if not tokens or len(tokens) != len(ner_tags):
                valid_pantun = False
                break
            labels = [LABEL2ID[BIO_TO_4CLASS.get(t.strip().upper(), "O")] for t in ner_tags]
            converted_lines.append({"tokens": tokens, "labels": labels})
            all_labels_in_pantun.extend(labels)

        if not valid_pantun:
            skipped += 1
            continue

        converted_pantuns.append({
            "pantun_id": item.get("pantun_id"),
            "lines": converted_lines,
            "all_labels": all_labels_in_pantun,
        })

    print(f"[DATASET] Berhasil konversi {len(converted_pantuns)} bait pantun (dilewati: {skipped}).")
    return converted_pantuns


def load_slang_terms_csv(csv_path: str) -> set[str]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"File slang tidak ditemukan: {csv_path}")

    terms = set()
    header_candidates = {"slang", "kata", "term", "istilah", "word"}

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for row_idx, row in enumerate(reader):
            if not row:
                continue
            for col in row:
                term = str(col).strip().lower()
                if not term:
                    continue
                if row_idx == 0 and term in header_candidates:
                    continue
                terms.add(term)

    if not terms:
        raise ValueError(f"File slang kosong atau tidak terbaca: {csv_path}")

    return terms


def augment_skt_in_train_records(train_records: list[dict], multiplier: int = 3, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    augmented = list(train_records)
    skt_id = LABEL2ID["SKT"]

    for rec in train_records:
        if skt_id not in rec["labels"]:
            continue
        for _ in range(multiplier):
            new_tokens = []
            for tok, lbl in zip(rec["tokens"], rec["labels"]):
                if lbl == skt_id:
                    cand = rng.choice(COMMON_ID_ABBR)
                    new_tokens.append(cand.upper() if rng.random() < 0.5 else cand.lower())
                else:
                    new_tokens.append(tok)
            augmented.append({"tokens": new_tokens, "labels": list(rec["labels"])})

    return augmented


class CharVocab:
    def __init__(self):
        self.char2idx = {"<PAD>": 0, "<UNK>": 1}
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'-"
        for ch in chars:
            self.char2idx[ch] = len(self.char2idx)

    def encode_word(self, word: str, max_word_len: int = 16) -> list[int]:
        ids = [self.char2idx.get(ch, 1) for ch in word.lower()[:max_word_len]]
        return ids + [0] * (max_word_len - len(ids))

    def __len__(self):
        return len(self.char2idx)


class HybridPantunDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        tokenizer,
        char_vocab: CharVocab,
        slang_set=None,
        max_seq_len: int = 128,
        max_word_len: int = 16,
    ):
        self.records = records
        self.tokenizer = tokenizer
        self.char_vocab = char_vocab
        self.slang_set = slang_set if slang_set is not None else set()
        self.max_seq_len = max_seq_len
        self.max_word_len = max_word_len

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        words = rec["tokens"]
        labels = rec["labels"]
        enc = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )
        word_ids = enc.word_ids(batch_index=0)

        word_subword_map = []
        valid_words = []
        valid_labels = []
        seen_widx = set()

        for sub_idx, w_idx in enumerate(word_ids):
            if w_idx is not None and w_idx not in seen_widx:
                seen_widx.add(w_idx)
                word_subword_map.append(sub_idx)
                valid_words.append(words[w_idx])
                valid_labels.append(labels[w_idx])

        char_ids = [self.char_vocab.encode_word(w, self.max_word_len) for w in valid_words]
        exp_feats = [extract_word_explicit_features(w, self.slang_set, word_idx=i) for i, w in enumerate(valid_words)]

        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "word_subword_map": torch.tensor(word_subword_map, dtype=torch.long),
            "char_ids": torch.tensor(char_ids, dtype=torch.long),
            "explicit_feats": torch.tensor(exp_feats, dtype=torch.float),
            "labels": torch.tensor(valid_labels, dtype=torch.long),
        }


def hybrid_collate_fn(batch: list[dict]) -> dict:
    max_sub_len = max(x["input_ids"].size(0) for x in batch)
    max_words = max(x["labels"].size(0) for x in batch)
    max_char_len = batch[0]["char_ids"].size(1)
    bsz = len(batch)

    input_ids = torch.zeros((bsz, max_sub_len), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_sub_len), dtype=torch.long)
    word_subword_map = torch.zeros((bsz, max_words), dtype=torch.long)
    char_ids = torch.zeros((bsz, max_words, max_char_len), dtype=torch.long)
    explicit_feats = torch.zeros((bsz, max_words, 9), dtype=torch.float)
    labels = torch.full((bsz, max_words), fill_value=-100, dtype=torch.long)

    for i, item in enumerate(batch):
        s_len = item["input_ids"].size(0)
        w_len = item["labels"].size(0)
        input_ids[i, :s_len] = item["input_ids"]
        attention_mask[i, :s_len] = item["attention_mask"]
        word_subword_map[i, :w_len] = item["word_subword_map"]
        char_ids[i, :w_len, :] = item["char_ids"]
        explicit_feats[i, :w_len, :] = item["explicit_feats"]
        labels[i, :w_len] = item["labels"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "word_subword_map": word_subword_map,
        "char_ids": char_ids,
        "explicit_feats": explicit_feats,
        "labels": labels,
    }


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_pantun_stratify_key(labels: list[int]) -> int:
    label_set = set(labels)
    if 2 in label_set:
        return 2
    if 1 in label_set:
        return 1
    if 3 in label_set:
        return 3
    return 0


@torch.no_grad()
def evaluate_model(model, val_loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for batch in val_loader:
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        out = model(
            input_ids=batch_dev["input_ids"],
            attention_mask=batch_dev["attention_mask"],
            word_subword_map=batch_dev["word_subword_map"],
            char_ids=batch_dev["char_ids"],
            explicit_feats=batch_dev["explicit_feats"],
            labels=batch_dev["labels"],
            loss_fn=loss_fn,
        )
        total_loss += out["loss"].item()
        preds = torch.argmax(out["logits"], dim=-1).cpu().numpy()
        targets = batch["labels"].numpy()

        for p_seq, t_seq in zip(preds, targets):
            for p, t in zip(p_seq, t_seq):
                if t != -100:
                    all_preds.append(int(p))
                    all_targets.append(int(t))

    avg_loss = total_loss / max(1, len(val_loader))
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return avg_loss, macro_f1, all_targets, all_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-json", required=True, help="Path JSON/JSONL data training")
    parser.add_argument("--save-dir", required=True, help="Folder output model")
    parser.add_argument("--model-name", default="indobenchmark/indobert-base-p1")
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bert-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-seq-len", type=int, default=48)
    parser.add_argument("--max-word-len", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument(
        "--slang-csv",
        default="/content/drive/MyDrive/slang.csv",
        help="Path file CSV slang",
    )
    parser.add_argument(
        "--class-weights",
        nargs=4,
        type=float,
        default=[1.0, 6.0, 8.0, 5.0],
        help="Urutan bobot: O ASG SKT NONSTD",
    )
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    set_seed(args.seed)

    run_started_at = datetime.now().astimezone().isoformat()
    metrics_jsonl_path = os.path.join(args.save_dir, "training_metrics.jsonl")
    best_reports_path = os.path.join(args.save_dir, "best_reports.txt")
    summary_json_path = os.path.join(args.save_dir, "training_summary.json")
    best_model_dir = os.path.join(args.save_dir, "best_model")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    slang_set_ref = load_slang_terms_csv(args.slang_csv)
    print(f"[INFO] Jumlah slang term: {len(slang_set_ref)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, do_lower_case=True)
    char_vocab = CharVocab()

    with open(os.path.join(args.save_dir, "char_vocab.json"), "w", encoding="utf-8") as f:
        json.dump(char_vocab.char2idx, f, ensure_ascii=False, indent=2)

    all_pantuns = load_and_convert_json_dataset(args.train_json)
    stratify_keys = [get_pantun_stratify_key(p["all_labels"]) for p in all_pantuns]

    skf = StratifiedKFold(n_splits=args.num_folds, shuffle=True, random_state=args.seed)
    fold_best_scores = []
    fold_summaries = []
    weights_tensor = torch.tensor(args.class_weights, dtype=torch.float).to(device)
    cost_matrix_tensor = torch.tensor(DEFAULT_COST_MATRIX, dtype=torch.float, device=device)
    global_best_val_f1 = -1.0
    global_best_ckpt_path = os.path.join(args.save_dir, "best_hybrid_global.pt")
    global_best_fold = None
    global_best_epoch = None

    with open(metrics_jsonl_path, "w", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "event": "run_started",
                    "started_at": run_started_at,
                    "train_json": args.train_json,
                    "save_dir": args.save_dir,
                    "model_name": args.model_name,
                    "num_folds": args.num_folds,
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "bert_lr": args.bert_lr,
                    "head_lr": args.head_lr,
                    "weight_decay": args.weight_decay,
                    "max_seq_len": args.max_seq_len,
                    "max_word_len": args.max_word_len,
                    "seed": args.seed,
                    "focal_gamma": args.focal_gamma,
                    "class_weights": args.class_weights,
                    "slang_csv": args.slang_csv,
                    "slang_terms_count": len(slang_set_ref),
                    "device": str(device),
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    for fold, (train_idx, val_idx) in enumerate(skf.split(all_pantuns, stratify_keys), start=1):
        print(f"\n{'=' * 65}")
        print(f"MEMULAI FOLD {fold}/{args.num_folds} | Train: {len(train_idx)} | Val: {len(val_idx)}")
        print(f"{'=' * 65}")

        base_train_records = [ln for i in train_idx for ln in all_pantuns[i]["lines"]]
        val_records = [ln for i in val_idx for ln in all_pantuns[i]["lines"]]

        train_records = augment_synthetic_nonstd(base_train_records, aug_ratio=0.15, seed=args.seed + fold + 100)
        train_records = augment_skt_in_train_records(train_records, multiplier=8, seed=args.seed + fold)

        train_ds = HybridPantunDataset(
            train_records, tokenizer, char_vocab, slang_set_ref, args.max_seq_len, args.max_word_len
        )
        val_ds = HybridPantunDataset(
            val_records, tokenizer, char_vocab, slang_set_ref, args.max_seq_len, args.max_word_len
        )

        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=hybrid_collate_fn
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=hybrid_collate_fn
        )

        model = HybridPantunWordClassifier(
            bert_model_name=args.model_name,
            char_vocab_size=len(char_vocab),
            num_explicit_feats=9,
            num_labels=4,
        ).to(device)

        loss_fn = CostSensitiveFocalLoss(
            class_weights=weights_tensor,
            cost_matrix=cost_matrix_tensor,
            gamma=args.focal_gamma,
            ignore_index=-100,
        )

        optimizer_grouped_parameters = [
            {"params": model.bert.parameters(), "lr": args.bert_lr, "weight_decay": args.weight_decay},
            {"params": model.char_cnn.parameters(), "lr": args.head_lr, "weight_decay": args.weight_decay},
            {"params": model.explicit_proj.parameters(), "lr": args.head_lr, "weight_decay": args.weight_decay},
            {"params": model.classifier.parameters(), "lr": args.head_lr, "weight_decay": args.weight_decay},
        ]
        optimizer = AdamW(optimizer_grouped_parameters)
        total_steps = len(train_loader) * args.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps,
        )

        best_val_f1 = -1.0
        fold_best_epoch = None

        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss = 0.0

            for batch in tqdm(train_loader, desc=f"Fold {fold} | Epoch {epoch}/{args.epochs}", leave=False):
                optimizer.zero_grad()
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                out = model(
                    input_ids=batch_dev["input_ids"],
                    attention_mask=batch_dev["attention_mask"],
                    word_subword_map=batch_dev["word_subword_map"],
                    char_ids=batch_dev["char_ids"],
                    explicit_feats=batch_dev["explicit_feats"],
                    labels=batch_dev["labels"],
                    loss_fn=loss_fn,
                )
                loss = out["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                train_loss += loss.item()

            avg_train_loss = train_loss / max(1, len(train_loader))
            val_loss, val_macro_f1, y_true, y_pred = evaluate_model(model, val_loader, loss_fn, device)
            print(
                f"Epoch {epoch:02d} | Train Loss: {avg_train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Macro-F1: {val_macro_f1:.4f}"
            )

            is_fold_best = False
            is_global_best = False
            best_report_text = None
            if val_macro_f1 > best_val_f1:
                best_val_f1 = val_macro_f1
                fold_best_epoch = epoch
                is_fold_best = True
                best_report_text = classification_report(
                    y_true,
                    y_pred,
                    target_names=["O", "ASG", "SKT", "NONSTD"],
                    digits=4,
                    zero_division=0,
                )
                print(best_report_text)
                if val_macro_f1 > global_best_val_f1:
                    global_best_val_f1 = val_macro_f1
                    global_best_fold = fold
                    global_best_epoch = epoch
                    is_global_best = True
                    # torch.save(
                    #     {
                    #         "fold": fold,
                    #         "epoch": epoch,
                    #         "val_macro_f1": global_best_val_f1,
                    #         "model_state_dict": model.state_dict(),
                    #         "config": {
                    #             "bert_model_name": args.model_name,
                    #             "char_vocab_size": len(char_vocab),
                    #             "num_explicit_feats": 8,
                    #             "num_labels": 4,
                    #             "max_seq_len": args.max_seq_len,
                    #             "max_word_len": args.max_word_len,
                    #             "id2label": {0: "O", 1: "ASG", 2: "SKT", 3: "NONSTD"},
                    #         },
                    #     },
                    #     global_best_ckpt_path,
                    # )
                    model.save_pretrained(
                        best_model_dir,
                        tokenizer=tokenizer,
                        char_vocab=char_vocab,
                        extra_meta={
                            "best_fold": fold,
                            "best_epoch": epoch,
                            "val_macro_f1": float(global_best_val_f1),
                            "max_seq_len": args.max_seq_len,
                            "max_word_len": args.max_word_len,
                        },
                    )
                    print(
                        f"[GLOBAL BEST UPDATED] Fold {fold} Epoch {epoch} "
                        f"Macro-F1: {global_best_val_f1:.4f} -> {global_best_ckpt_path}"
                    )

            with open(metrics_jsonl_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "event": "epoch_end",
                            "fold": fold,
                            "epoch": epoch,
                            "train_loss": avg_train_loss,
                            "val_loss": val_loss,
                            "val_macro_f1": val_macro_f1,
                            "is_fold_best": is_fold_best,
                            "is_global_best": is_global_best,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if best_report_text is not None:
                with open(best_reports_path, "a", encoding="utf-8") as f:
                    f.write(f"[FOLD {fold} | EPOCH {epoch} | Val Macro-F1 {val_macro_f1:.4f}]\n")
                    f.write(best_report_text)
                    f.write("\n\n")

        print(f"[FOLD {fold}] Best Val Macro-F1: {best_val_f1:.4f}")
        fold_best_scores.append(best_val_f1)
        fold_summary = {
            "fold": fold,
            "train_size": len(train_idx),
            "val_size": len(val_idx),
            "best_val_macro_f1": best_val_f1,
            "best_epoch": fold_best_epoch,
        }
        fold_summaries.append(fold_summary)
        with open(metrics_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "fold_end", **fold_summary}, ensure_ascii=False) + "\n")

    print(f"\n{'=' * 65}")
    print(f"RINGKASAN {args.num_folds}-FOLD | Mean Macro-F1: {np.mean(fold_best_scores):.4f} ± {np.std(fold_best_scores):.4f}")
    print(f"Per-Fold Scores: {[round(s, 4) for s in fold_best_scores]}")
    if global_best_val_f1 >= 0:
        print(f"Checkpoint global terbaik: {global_best_ckpt_path} | Macro-F1: {global_best_val_f1:.4f}")
    print(f"{'=' * 65}")

    run_summary = {
        "started_at": run_started_at,
        "completed_at": datetime.now().astimezone().isoformat(),
        "train_json": args.train_json,
        "save_dir": args.save_dir,
        "model_name": args.model_name,
        "num_folds": args.num_folds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "slang_csv": args.slang_csv,
        "slang_terms_count": len(slang_set_ref),
        "device": str(device),
        "mean_macro_f1": float(np.mean(fold_best_scores)),
        "std_macro_f1": float(np.std(fold_best_scores)),
        "fold_best_scores": [float(x) for x in fold_best_scores],
        "fold_summaries": fold_summaries,
        "global_best": {
            "val_macro_f1": float(global_best_val_f1) if global_best_val_f1 >= 0 else None,
            "fold": global_best_fold,
            "epoch": global_best_epoch,
            "checkpoint_path": global_best_ckpt_path if global_best_val_f1 >= 0 else None,
        },
        "artifacts": {
            "metrics_jsonl": metrics_jsonl_path,
            "best_reports_txt": best_reports_path,
            "summary_json": summary_json_path,
            "char_vocab_json": os.path.join(args.save_dir, "char_vocab.json"),
        },
    }
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(run_summary, f, ensure_ascii=False, indent=2)
    with open(metrics_jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "run_completed", "summary_json": summary_json_path}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
