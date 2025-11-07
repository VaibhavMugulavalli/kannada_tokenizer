# Kannada Byte-Pair Encoding (BPE) Tokenizer Training Script

This repository contains a complete implementation of a **Kannada-specific Byte Pair Encoding (BPE)** tokenizer that supports GPU acceleration (CUDA) for fast training, accurate Unicode grapheme handling, and robust compression reporting.

---

## 🧠 Overview

This tokenizer is designed for the **Kannada language**, built to efficiently segment text at the **grapheme-cluster level** (aksharas). It supports both **CPU** and **CUDA GPU** execution, enabling faster initial pair-counting steps on large corpora.

The training script automatically cleans, normalizes, tokenizes, merges, and saves the trained BPE model as a JSON file. It also computes compression metrics to evaluate efficiency.

---

## ⚙️ Features

* ✅ **Kannada-only tokenization** using `\p{InKannada}` Unicode block.
* ✅ **Grapheme-cluster awareness** with `regex` (`\X`) for correct akshara grouping.
* ✅ **CUDA acceleration** (optional) for fast pair frequency computation.
* ✅ **Adaptive merging** with configurable `min_pair_freq`.
* ✅ **Compression analysis** to report average graphemes per token and byte ratios.
* ✅ **Unlimited vocabulary growth** (no cap) for language coverage.
* ✅ **UTF-8 safe**, compatible with PyTorch & Transformers.

---

## 🧩 Folder Structure

```
Kannada_Tokenizer/
├── tokenizer.py                # Training and encoding script
├── train_dataset.txt           # UTF-8 Kannada corpus
├── kannada_bpe_kn_cuda.json    # Saved tokenizer model (output)
├── README.md                   # This file
└── app/                        # (optional) Hugging Face Spaces visualizer
```

---

## 🚀 Usage Instructions

### 1️⃣ Install dependencies

```bash
pip install torch regex tqdm
```

> ⚡ If CUDA is available, it will automatically be used for pair frequency computation.

---

### 2️⃣ Prepare your Kannada corpus

Create or download a **UTF-8** text file with only Kannada content:

```
train_dataset.txt
```

Each line can contain natural sentences, paragraphs, or entire documents. The tokenizer will automatically normalize and pre-tokenize it.

---

### 3️⃣ Run the training script

```bash
python tokenizer.py
```

This will:

* Normalize and clean the corpus.
* Train the BPE model using GPU (if available).
* Save the trained model as a JSON file.
* Print compression metrics.

---

### 4️⃣ Check training report

At the end of training, you will see something like:

```json
{
  "unique_words": 32348,
  "base_vocab": 618,
  "final_vocab": 11938,
  "merges": 11320,
  "device": "cuda"
}
```

And a **compression report**:

```json
{
  "graphemes": 729157,
  "tokens": 230958,
  "ratio_graphemes_per_token": 3.60,
  "raw_utf8_bytes": 3852319,
  "encoded_bytes_assumed": 461916,
  "ratio_bytes_per_token_assumed": 8.33
}
```

> ✅ This indicates a **compression ratio of 3.6×**, meaning each token encodes ~3.6 aksharas on average.

---

## 🧮 Compression Ratio Interpretation

| Metric                          | Description                         | Ideal Range            |
| ------------------------------- | ----------------------------------- | ---------------------- |
| `ratio_graphemes_per_token`     | Avg. aksharas represented per token | ≥ **3.2×** (excellent) |
| `raw_utf8_bytes`                | Original corpus size in bytes       | —                      |
| `encoded_bytes_assumed`         | Estimated encoded token bytes       | —                      |
| `ratio_bytes_per_token_assumed` | Byte-level compression ratio        | ≥ **3×**               |

> You can resume training with a **lower `min_pair_freq`** (e.g., from 5 → 3) to increase compression further.

---

## 💾 Output Model

After training, the model is saved as:

```
kannada_bpe_kn_cuda.json
```

This JSON contains:

```json
{
  "id2sym": ["<pad>", "<bos>", "<eos>", "<unk>", "▁", "ನ", "ಮ", ...],
  "merges": [[5, 8], [8, 10], ...],
  "specials": ["<pad>", "<bos>", "<eos>", "<unk>"],
  "delim": "▏"
}
```

This model can be directly loaded by your tokenizer runtime or the Hugging Face Spaces visualizer (`app.py`).

---

## 🧰 Advanced Options

### 1️⃣ Modify merge threshold

```python
MIN_PAIR_FREQ = 5  # default
```

Lower this to allow more merges, increasing compression at the cost of vocabulary growth.

### 2️⃣ Enable space-prefix tokens

In `words_to_grapheme_seqs()`, add:

```python
out.append(tuple(["▁"] + gs + ["</w>"]))
```

This improves performance for word-level merges like `▁ಮನೆ`, `▁ಇದು`, etc.

### 3️⃣ Resume training for better compression

If your ratio < 3.2, continue training with:

```python
resume_training(bpe, corpus, new_min_pair_freq=3)
```

---

## 🔍 Example Usage

### Encode / Decode sample

```python
from pathlib import Path
from tokenizer import KannadaBPE_CUDA

bpe = KannadaBPE_CUDA.load("kannada_bpe_kn_cuda.json")

text = "ನಮಸ್ಕಾರ ಬೆಂಗಳೂರಿಗೆ ಸ್ವಾಗತ!"
encoded = bpe.encode(text)
decoded = bpe.decode(encoded)

print(encoded)
print(decoded)
```

---

## 📊 Evaluating Compression on Test Corpus

You can evaluate the trained tokenizer on any held-out dataset using:

```python
from tokenizer import compression_report
report = compression_report(bpe, test_text)
print(report)
```

Expected output:

```json
{
  "ratio_graphemes_per_token": 3.45,
  "ratio_bytes_per_token_assumed": 8.20
}
```

---

## 🧠 Key Insights

* **Higher merge depth** → better compression, larger vocab.
* **Space prefix (▁)** greatly improves performance on natural sentences.
* **Resuming training** with a smaller threshold (3) boosts the ratio above 3.2×.
* Kannada grapheme clusters ensure morphologically stable tokens.

---

## 🧩 Compatibility

* Python 3.8+
* PyTorch ≥ 2.0
* regex ≥ 2024.5.15

Supports both **Windows**, **Linux**, and **macOS** environments.

---

## 📦 License

MIT License — freely usable for research, academic, and commercial projects.

---

## 🙌 Credits

Developed by **Vaibhav Mugulavalli** as part of a project on efficient Kannada language tokenization.

Inspired by concepts from:

* Google SentencePiece
* OpenAI TikToken
* Hugging Face Tokenizers

> 💡 If you achieved a compression ratio of **>3.2×**, your model is performing exceptionally well!
