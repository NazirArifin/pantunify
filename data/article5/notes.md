**Bisa.** Peningkatan prediksi `SKT` (singkatan) pada model hibrida Anda sangat memungkinkan dan berdampak langsung pada pengurangan ketergantungan terhadap aturan *override* di tahap *Switchboard*.

Ada dua penyebab utama mengapa model saraf Anda saat ini lemah di kelas `SKT`:

1. **Kelangkaan Data (*Extreme Class Imbalance*):** Di seluruh korpus, jumlah token `SKT` hanya sekitar 6–9 token per *fold* validasi (~0,2% dari total token), sehingga variasi singkatan seperti `ktp`, `php`, atau `stnk` belum cukup dipelajari bobot IndoBERT maupun `CharCNN`.


2. **Kelemahan Fitur Eksplisit ke-7 (`in_id_or_slang`):** Saat ini fitur tersebut mengecek `ID_STEMMER.stem(lower) != lower`, yang **hanya bernilai `1.0` untuk kata berimbuhan**. Untuk kata dasar 3 huruf (`aku`, `tas`, `kue`) maupun singkatan 3 huruf (`atm`, `sim`, `pln`), hasil *stemming*-nya sama-sama tidak berubah (`== lower`), sehingga fitur eksplisit gagal membedakan keduanya.

Berikut empat langkah konkret di dalam `train_hybrid_all_in_one.py` untuk mendongkrak F1 mentah kelas `SKT`:

---

### 1. *In-Fold Synthetic Augmentation* Khusus `SKT` (Paling Berdampak)

Karena data `SKT` sangat sedikit, Anda dapat menyuntikkan variasi singkatan Indonesia secara otomatis **khusus di dalam `train_records` tiap *fold*** (setelah `StratifiedKFold` membagi data, sehingga bebas *data leakage* ke set validasi).

Tambahkan daftar singkatan umum bahasa Indonesia dan fungsi augmentasi berikut di `train_hybrid_all_in_one.py`:

```python
COMMON_ID_ABBR = [
    "ktp", "sim", "stnk", "bpkb", "kk", "npwp", "bpjs", "atm", "pin", "otp",
    "php", "pdkt", "baper", "clbk", "ldr", "cod", "po", "dp", "tf", "dm", "vc",
    "dpr", "mpr", "kpk", "tni", "polri", "pns", "asn", "bumn", "umkm", "rt", "rw",
    "pln", "pdam", "bbm", "lpg", "spbu", "krl", "mrt", "lrt", "tol", "bandara",
    "sd", "smp", "sma", "smk", "s1", "s2", "s3", "ipk", "sks", "kkn", "pkl", "uts", "uas",
    "tv", "hp", "ac", "wc", "wifi", "usb", "pc", "cpu", "ram", "ssd", "ig", "wa", "fb",
    "rs", "igd", "icu", "ugd", "puskesmas", "kb", "imunisasi", "tbc", "dbd",
    "kg", "km", "cm", "mm", "gr", "ml", "cc", "rp", "pp", "ppkm", "psbb", "wfh", "wfo",
    "ceo", "hrd", "it", "cs", "pr", "mc", "dj", "vip", "vvip", "ri", "nkri", "pbb", "who"
]

def augment_skt_in_train_records(train_records: list[dict], multiplier: int = 3, seed: int = 42) -> list[dict]:
    """
    Membuat variasi baris training dengan mengganti token SKT yang ada
    menggunakan daftar singkatan Indonesia (dengan variasi huruf kecil & kapital).
    """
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
                    # 50% kapital penuh (KTP), 50% huruf kecil (ktp)
                    new_tokens.append(cand.upper() if rng.random() < 0.5 else cand.lower())
                else:
                    new_tokens.append(tok)
            augmented.append({"tokens": new_tokens, "labels": list(rec["labels"])})

    return augmented

```

Panggil fungsi tersebut tepat setelah pemecahan `train_records` di dalam loop *K-Fold*:

```python
train_records = [ln for i in train_idx for ln in all_pantuns[i]["lines"]]
train_records = augment_skt_in_train_records(train_records, multiplier=4, seed=args.seed + fold)
val_records = [ln for i in val_idx for ln in all_pantuns[i]["lines"]]

```

*Efeknya:* Model akan melihat ratusan contoh konteks pantun dengan beragam singkatan (`ktp`, `KTP`, `php`, `PHP`, `sim`, `bbm`) sekaligus mengaktifkan fitur `is_all_upper` saat *training*.

---

### 2. Perbaiki Fitur Eksplisit dengan Kamus Kata Dasar Sastrawi

Alih-alih hanya mengecek perubahan imbuhan (`stem(lower) != lower`), muat kamus kata dasar bawaan Sastrawi (berisi ~29.000 kata dasar bahasa Indonesia) dan gabungkan dengan kolom kata baku (`formal`) dari `slang.csv`.

```python
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.Dictionary.ArrayDictionary import ArrayDictionary

# Muat daftar kata dasar baku bahasa Indonesia dari paket Sastrawi
def load_indonesian_root_words() -> set[str]:
    import Sastrawi
    dict_path = os.path.join(os.path.dirname(Sastrawi.__file__), "Stemmer", "data", "kata-dasar.txt")
    if os.path.exists(dict_path):
        with open(dict_path, "r", encoding="utf-8") as f:
            return {line.strip().lower() for line in f if line.strip()}
    return set()

ID_ROOT_WORDS = load_indonesian_root_words()

```

Lalu di dalam `extract_word_explicit_features`, ubah perhitungan `in_id_or_slang` menjadi:

```python
    stemmed = ID_STEMMER.stem(lower)
    is_valid_id_word = (stemmed in ID_ROOT_WORDS) or (stemmed != lower)
    in_id_or_slang = 1.0 if (is_valid_id_word or (slang_set is not None and lower in slang_set)) else 0.0

```

*Efeknya:* Kata seperti `aku`, `tas`, `kue`, `bawa` akan bernilai **`1.0`** (kata dasar valid Indonesia), sedangkan `ktp`, `php`, `atm`, `sim`, `pln` akan bernilai **`0.0`**, sehingga lapisan `explicit_proj` memiliki pemisah yang sangat tegas antara kata baku pendek dan singkatan.

---

### 3. Selaraskan `CharVocab` agar *Case-Insensitive*

Pada kelas `CharVocab`, ubah `encode_word` agar selalu mengonversi karakter ke `.lower()` sebelum memetakan ke `char2idx`:

```python
    def encode_word(self, word: str, max_word_len: int = 16) -> list[int]:
        ids = [self.char2idx.get(ch, 1) for ch in word.lower()[:max_word_len]]
        return ids + [0] * (max_word_len - len(ids))

```

Dengan cara ini, `CharCNN` tetap fokus mempelajari struktur konsonan-vokal kata tanpa terpecah antara karakter huruf besar dan huruf kecil, sementara informasi kapitalisasi tetap ditangkap oleh fitur eksplisit `is_all_upper`.

---

### 4. Sesuaikan Matriks Penalti untuk `SKT`

Pada `DEFAULT_COST_MATRIX`, tingkatkan penalti kesalahan arah `SKT -> O` dan `SKT -> NONSTD` agar model tidak ragu menandai singkatan nirvokal sebagai `SKT` alih-alih melemparnya ke `NONSTD` (`slang`) atau `O`:

```python
DEFAULT_COST_MATRIX = [
    # Pred:  O    ASG   SKT  NONSTD
    [       0.0,  1.2,  1.0,  0.4],  # Target: O
    [       2.5,  0.0,  1.5,  1.0],  # Target: ASG
    [       3.5,  1.5,  0.0,  2.0],  # Target: SKT (hukum berat jika ditebak O atau NONSTD)
    [       2.0,  1.0,  1.5,  0.0],  # Target: NONSTD
]

```

Keempat penyesuaian ini juga memperkuat argumen **Studi Ablasi** untuk artikel jurnal Anda: skor *Raw Hybrid Classifier* untuk `SKT` akan naik signifikan sebelum menyentuh lapisan *Symbolic Post-Tagging Overrides* di *Stage 1*.