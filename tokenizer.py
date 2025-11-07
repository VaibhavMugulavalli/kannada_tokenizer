# -*- coding: utf-8 -*-
import json, unicodedata, heapq
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Tuple, Dict, Iterable

import regex as rx            # pip install regex
import torch                  # pip install torch

# ===================== USER SETTINGS =====================
CORPUS_PATH   = Path(r"C:\Cursor\Kannada_Tokenizer\train_dataset.txt")  # your UTF-8 Kannada-only .txt
MIN_PAIR_FREQ = 5                           # first phase threshold
RESUME_MIN_PAIR_FREQ = 2                   # OPTIONAL: continue training at this lower threshold
DO_RESUME     = True                       # set False to skip the resume phase
MODEL_SAVE    = "kannada_bpe_kn_cuda.json"
USE_CUDA      = torch.cuda.is_available()
DEVICE        = torch.device("cuda" if USE_CUDA else "cpu")
BATCH_WORDS   = 20000   # how many word sequences to process per GPU batch (only used if CUDA counting runs)
# =========================================================

# ---------- Kannada-only normalization & pretokenization ----------
# Keep Kannada block + marks + ZWJ/ZWNJ + virama; drop everything else.
KANNADA_ONLY_RX = rx.compile(r"[^ \p{InKannada}\p{M}\u200C\u200D\u0CCD]+")
SPACE_RX        = rx.compile(r"\s+")
GRAPHEME_RX     = rx.compile(r"\X")  # akṣara-safe

def normalize_kannada_only(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = KANNADA_ONLY_RX.sub(" ", s)   # drop non-Kannada to spaces
    s = SPACE_RX.sub(" ", s).strip()
    # trim stray ZWJ/ZWNJ near spaces (stability)
    s = rx.sub(r" ?[\u200C\u200D]+ ?", " ", s)
    return s

def words_to_grapheme_seqs(line: str) -> List[Tuple[str, ...]]:
    """
    Kannada-only, SentencePiece-style: each word becomes
    ['▁', <grapheme1>, <grapheme2>, ..., '</w>']
    The leading '▁' helps learn 'space+stem' merges, boosting compression.
    """
    if not line:
        return []
    out = []
    for w in line.split(" "):
        if not w:
            continue
        gs = GRAPHEME_RX.findall(w)
        if gs:
            out.append(tuple(["▁"] + gs + ["</w>"]))  # <— prefix space marker
    return out

# ---------------- BPE with CUDA-accelerated pair counting ----------------
class KannadaBPE_CUDA:
    def __init__(self, min_pair_freq: int = 5):
        self.min_pair_freq = min_pair_freq
        self.specials = ["<pad>", "<bos>", "<eos>", "<unk>"]  # DO NOT put '▁' here; we want it to merge
        self.delim = "▏"  # internal joiner for merged symbols

        self.id2sym: List[str] = []
        self.sym2id: Dict[str, int] = {}
        self.merges: List[Tuple[int, int]] = []

        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.unk_id = 3

    def _reindex(self, vocab_syms: List[str]):
        self.id2sym = list(vocab_syms)
        self.sym2id = {s: i for i, s in enumerate(self.id2sym)}

    @staticmethod
    def _pairs(seq: Tuple[int, ...]) -> Iterable[Tuple[int, int]]:
        for i in range(len(seq) - 1):
            yield (seq[i], seq[i+1])

    def _merge_seq(self, seq: Tuple[int, ...], a: int, b: int, new_id: int) -> Tuple[int, ...]:
        out = []
        i = 0
        while i < len(seq):
            if i < len(seq)-1 and seq[i] == a and seq[i+1] == b:
                out.append(new_id); i += 2
            else:
                out.append(seq[i]); i += 1
        return tuple(out)

    # ---- GPU-accelerated pair counting over a batch of sequences ----
    def _count_pairs_gpu_batch(self, seqs: List[Tuple[int, ...]], freqs: List[int], vocab_size: int) -> Dict[Tuple[int,int], int]:
        """
        seqs: list of ID tuples (variable length)
        freqs: list of integer frequencies per sequence
        Returns: dict {(a,b): count}
        """
        if not seqs:
            return {}

        pair_hashes = []
        pair_weights = []
        for seq, f in zip(seqs, freqs):
            if len(seq) < 2:
                continue
            a = torch.tensor(seq[:-1], device=DEVICE, dtype=torch.int64)
            b = torch.tensor(seq[1:],  device=DEVICE, dtype=torch.int64)
            h = a * vocab_size + b                    # perfect hash for (a,b)
            pair_hashes.append(h)
            pair_weights.append(torch.full_like(h, fill_value=int(f)))

        if not pair_hashes:
            return {}

        H = torch.cat(pair_hashes, dim=0)
        W = torch.cat(pair_weights, dim=0)

        # Aggregate identical hashes with weights
        uniq, inv = torch.unique(H, return_inverse=True)
        counts = torch.zeros(uniq.size(0), device=DEVICE, dtype=torch.int64)
        counts.scatter_add_(0, inv, W)

        # Bring back to CPU and decode hashes
        uniq = uniq.cpu()
        counts = counts.cpu()

        out: Dict[Tuple[int,int], int] = {}
        for h, c in zip(uniq.tolist(), counts.tolist()):
            a = h // vocab_size
            b = h %  vocab_size
            out[(a, b)] = out.get((a,b), 0) + c
        return out

    def _build_initial(self, corpus_text: str):
        """Normalize, pretokenize -> word seqs; build counters and initial vocab."""
        norm = normalize_kannada_only(corpus_text)
        word_seqs = []
        for line in norm.split("\n"):
            word_seqs.extend(words_to_grapheme_seqs(line))

        word_counter = Counter(word_seqs)

        base_counter = Counter()
        for wseq, f in word_counter.items():
            base_counter.update(wseq)

        vocab = list(self.specials)
        for s, _ in base_counter.most_common():
            if s not in vocab:
                vocab.append(s)
        self._reindex(vocab)
        return word_counter

    def _count_pairs_initial(self, id_map: Dict[int, Tuple[Tuple[int,...], int]]):
        """Initial pair frequency + reverse index (CUDA batches if available)."""
        pair_freq: Dict[Tuple[int,int], int] = {}
        seq_containing: defaultdict[Tuple[int,int], set] = defaultdict(set)
        keys = list(id_map.keys())
        V = len(self.id2sym)

        if USE_CUDA:
            for start in range(0, len(keys), BATCH_WORDS):
                batch_keys  = keys[start:start+BATCH_WORDS]
                batch_seqs  = [id_map[k][0] for k in batch_keys]
                batch_freqs = [id_map[k][1] for k in batch_keys]
                pf = self._count_pairs_gpu_batch(batch_seqs, batch_freqs, V)
                for pair, c in pf.items():
                    pair_freq[pair] = pair_freq.get(pair, 0) + c
                for k in batch_keys:
                    seq, _ = id_map[k]
                    for p in self._pairs(seq):
                        seq_containing[p].add(k)
        else:
            for k, (seq, freq) in id_map.items():
                for p in self._pairs(seq):
                    pair_freq[p] = pair_freq.get(p, 0) + freq
                    seq_containing[p].add(k)

        return pair_freq, seq_containing

    def _build_heap(self, pair_freq: Dict[Tuple[int,int], int]):
        heap = []
        for pair, f in pair_freq.items():
            if f >= self.min_pair_freq:
                heapq.heappush(heap, (-f, pair))
        return heap

    def _id_map_from_word_counter(self, word_counter: Counter):
        id_map: Dict[int, Tuple[Tuple[int,...], int]] = {}
        for idx, (seq, freq) in enumerate(word_counter.items()):
            ids = tuple(self.sym2id.get(s, self.unk_id) for s in seq)
            id_map[idx] = (ids, freq)
        return id_map

    def _merge_loop(self, id_map, pair_freq, seq_containing):
        merges_done = 0
        heap = self._build_heap(pair_freq)

        while heap:
            negf, pair = heapq.heappop(heap)
            f_now = pair_freq.get(pair, 0)
            if f_now < self.min_pair_freq or -negf != f_now:
                continue  # stale

            a, b = pair
            new_sym = self.id2sym[a] + self.delim + self.id2sym[b]
            if new_sym in self.sym2id:
                continue

            new_id = len(self.id2sym)
            self.id2sym.append(new_sym)
            self.sym2id[new_sym] = new_id
            self.merges.append((a, b))
            merges_done += 1

            affected = seq_containing.get(pair, set())
            seq_containing[pair] = set()

            for seq_idx in list(affected):
                seq, freq = id_map[seq_idx]
                new_seq = self._merge_seq(seq, a, b, new_id)
                if new_seq == seq:
                    continue

                # decrement old pairs
                for op in self._pairs(seq):
                    if op in pair_freq:
                        pair_freq[op] -= freq
                        if pair_freq[op] <= 0:
                            pair_freq.pop(op, None)
                            seq_containing.pop(op, None)
                        else:
                            if op in seq_containing and seq_idx in seq_containing[op]:
                                seq_containing[op].discard(seq_idx)

                # increment new pairs
                for npair in self._pairs(new_seq):
                    pair_freq[npair] = pair_freq.get(npair, 0) + freq
                    seq_containing[npair].add(seq_idx)
                    if pair_freq[npair] >= self.min_pair_freq:
                        heapq.heappush(heap, (-pair_freq[npair], npair))

                id_map[seq_idx] = (new_seq, freq)

        return merges_done

    def train(self, corpus_text: str) -> Dict:
        # Build initial counters + vocab
        word_counter = self._build_initial(corpus_text)
        id_map = self._id_map_from_word_counter(word_counter)
        pair_freq, seq_containing = self._count_pairs_initial(id_map)
        merges_done = self._merge_loop(id_map, pair_freq, seq_containing)

        return {
            "unique_words": len(word_counter),
            "final_vocab": len(self.id2sym),
            "merges": merges_done,
            "device": str(DEVICE)
        }

    # ---------- Encode/Decode ----------
    def _build_trie(self):
        trie = {}
        for s, tid in self.sym2id.items():
            if s in ("<pad>", "<bos>", "<eos>", "<unk>"):
                continue
            node = trie
            for part in s.split(self.delim):
                node = node.setdefault(part, {})
            node["#"] = tid
        return trie

    def encode(self, text: str, add_bos=False, add_eos=False) -> List[int]:
        norm = normalize_kannada_only(text)
        words = []
        for chunk in norm.split(" "):
            c = chunk.strip()
            if not c:
                continue
            words.append(c)

        trie = self._build_trie()
        out = []
        if add_bos:
            out.append(self.sym2id.get("<bos>", 1))

        for w in words:
            # IMPORTANT: mirror training — prefix '▁' then graphemes + </w>
            gs = ["▁"] + GRAPHEME_RX.findall(w) + ["</w>"]
            i, n = 0, len(gs)
            while i < n:
                node = trie
                last_tid, last_len = None, 0
                j = i
                while j < n and gs[j] in node:
                    node = node[gs[j]]
                    if "#" in node:
                        last_tid, last_len = node["#"], (j - i + 1)
                    j += 1
                if last_tid is not None:
                    out.append(last_tid); i += last_len
                else:
                    out.append(self.sym2id.get(gs[i], self.unk_id)); i += 1

        if add_eos:
            out.append(self.sym2id.get("<eos>", 2))
        return out

    def decode(self, ids: List[int]) -> str:
        syms = [self.id2sym[i] if i < len(self.id2sym) else "<unk>" for i in ids]
        words, buf = [], []
        for s in syms:
            if s in ("<pad>", "<bos>", "<eos>"):
                continue
            for part in s.split(self.delim):
                if part == "</w>":
                    if buf:
                        # drop a leading ▁ and then join
                        if buf and buf[0] == "▁":
                            buf = buf[1:]
                        words.append("".join(buf)); buf=[]
                else:
                    buf.append(part)
        if buf:
            if buf and buf[0] == "▁":
                buf = buf[1:]
            words.append("".join(buf))
        return " ".join(words).strip()

    def save(self, path: str):
        obj = {
            "id2sym": self.id2sym,
            "merges": self.merges,
            "specials": self.specials,
            "delim": self.delim
        }
        Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "KannadaBPE_CUDA":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        self = cls()
        self.id2sym = obj["id2sym"]
        self.sym2id = {s:i for i,s in enumerate(self.id2sym)}
        self.merges = [tuple(p) for p in obj["merges"]]
        self.specials = obj["specials"]
        self.delim = obj.get("delim", "▏")
        return self

# ---------------- Compression Metric ----------------
def compression_report(model: KannadaBPE_CUDA, text: str, bytes_per_token_assumed: int = 2) -> Dict:
    norm = normalize_kannada_only(text)
    graphemes = [g for g in GRAPHEME_RX.findall(norm) if g.strip() != ""]
    ids = model.encode(norm)
    n_g, n_t = len(graphemes), len(ids)
    raw_bytes = len(norm.encode("utf-8"))
    enc_bytes = max(1, bytes_per_token_assumed) * max(1, n_t)
    return {
        "graphemes": n_g,
        "tokens": n_t,
        "ratio_graphemes_per_token": (n_g / n_t) if n_t else 0.0,
        "raw_utf8_bytes": raw_bytes,
        "encoded_bytes_assumed": enc_bytes,
        "ratio_bytes_per_token_assumed": (raw_bytes / enc_bytes) if enc_bytes else 0.0
    }

# ---------------- Optional: resume training at lower min_pair_freq ----------------
def resume_training(bpe: KannadaBPE_CUDA, corpus_text: str, new_min_pair_freq: int = 3) -> int:
    """
    Continue training from an existing model with a lower min_pair_freq.
    Rebuild pair counts using the current vocabulary, then keep merging.
    """
    bpe.min_pair_freq = new_min_pair_freq

    # Rebuild corpus into id sequences with current vocab
    norm = normalize_kannada_only(corpus_text)
    word_seqs = []
    for line in norm.split("\n"):
        word_seqs.extend(words_to_grapheme_seqs(line))
    word_counter = Counter(word_seqs)
    id_map = {}
    for idx, (seq, freq) in enumerate(word_counter.items()):
        ids = tuple(bpe.sym2id.get(s, bpe.unk_id) for s in seq)
        id_map[idx] = (ids, freq)

    # Recompute pair freqs + reverse index (CPU; small impact at this stage)
    pair_freq = Counter()
    seq_containing = defaultdict(set)
    for idx, (seq, freq) in id_map.items():
        for i in range(len(seq)-1):
            p = (seq[i], seq[i+1])
            pair_freq[p] += freq
            seq_containing[p].add(idx)

    merges_done = bpe._merge_loop(id_map, pair_freq, seq_containing)
    return merges_done

# ---------------- Run (no CLI) ----------------
if __name__ == "__main__":
    print(f"Using device: {DEVICE} (CUDA={USE_CUDA})")
    corpus = Path(CORPUS_PATH).read_text(encoding="utf-8")

    bpe = KannadaBPE_CUDA(min_pair_freq=MIN_PAIR_FREQ)
    report = bpe.train(corpus)
    print("\n✅ Training completed:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Final vocabulary size (phase-1): {len(bpe.id2sym)}")

    # OPTIONAL second phase to push compression > 3.2×
    if DO_RESUME and RESUME_MIN_PAIR_FREQ < MIN_PAIR_FREQ:
        extra = resume_training(bpe, corpus, new_min_pair_freq=RESUME_MIN_PAIR_FREQ)
        print(f"\n🔁 Continued training with min_pair_freq={RESUME_MIN_PAIR_FREQ}; additional merges: {extra}")
        print(f"Final vocabulary size (phase-2): {len(bpe.id2sym)}")

    bpe.save(MODEL_SAVE)
    print(f"\n📦 Saved model → {MODEL_SAVE}")

    sample = "ನಮಸ್ಕಾರ ಬೆಂಗಳೂರಿಗೆ ಸ್ವಾಗತ. ಇದು ಕನ್ನಡ BPE ಮಾದರಿ ಪರೀಕ್ಷೆ."
    enc = bpe.encode(sample, add_bos=True, add_eos=True)
    dec = bpe.decode(enc)
    print("\n🧩 Example")
    print("Tokens:", enc[:64], f"... (total {len(enc)})")
    print("Decoded:", dec)

    metrics = compression_report(bpe, corpus)
    print("\n📊 Compression report (on training corpus; use held-out for fairness):")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
