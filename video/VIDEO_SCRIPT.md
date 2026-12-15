# PR 6 Video Walkthrough Script (5–10 Minutes)

**File naming:** `DL_PR6_YourName_GRID.mp4` (MP4/MOV, ≤ 500 MB, face PiP visible throughout)  
**Goal:** Verbally explain the 7 graded core concepts in your own words while showing the corresponding cells/plots in `DL_PR6.ipynb`, ending with a **live** `text_toolkit()` run on a brand-new passage.

---

## 0:00 – 0:45 · Intro & Task 1 (Pipelines, Tokenizer, Anatomy)
- Briefly introduce yourself, the project title, and the three pretrained models (`distilbert-base-uncased-finetuned-sst-2-english`, `gpt2`, `t5-small`).
- Show Task 1.1 (`pipeline`), Task 1.4 (WordPiece sub-word splitting + `[CLS]`/`[SEP]`), and Task 1.6 (`6` layers, `12` heads, `768` dim, `66.96M` parameters).

## 0:45 – 2:15 · Concept 1 & Task 2 (Q, K, V & Why Divide by $\sqrt{d_k}$)
- Show **NumPy Attention Heatmap** (`plots/attention_scratch.png`, Task 2.2).
- **Explain Concept 1:**
  - Every token produces **Query** (what am I looking for), **Key** (what do I offer), and **Value** (what content I pass on).
  - Show Task 2.3 table (`d_k = 4` vs `256` with and without scaling): explain that dot-product variance grows proportionally to $d_k$, pushing softmax into saturation (`avg max prob -> 0.895` at $d_k=256$ unscaled) where gradients vanish; dividing by $\sqrt{d_k}$ keeps score standard deviation near `1.0`.
- Briefly show Task 2.6 (`np.allclose == True`, max diff `4.8e-8` against DistilBERT Layer 0 Head 0).

## 2:15 – 3:30 · Concepts 2 & 3 + Task 3 (Multi-Head Attention & Positional Encoding)
- Show **Real Attention Heads Grid** (`plots/attention_heads.png`, Task 3.2).
- **Explain Concept 2:** Multi-head attention splits `768` dims into `12 × 64` subspaces so different heads specialise simultaneously (e.g., `Layer 2 Head 3` linking `"it"` → `"animal"`, `Layer 3 Head 9` anchoring on `[SEP]`).
- Show Task 2.5 (order-blindness) + **Sinusoidal PE Heatmap** (`plots/positional_encoding.png`, Task 3.4) + **Learned Position Similarity** (`plots/learned_position_similarity.png`, Task 3.6).
- **Explain Concept 3:** Without position signals, self-attention is permutation-equivariant. Sinusoidal PE uses fixed multi-frequency waves (generalises to offsets), whereas BERT/DistilBERT learn a `512 × 768` table (explaining the 512-token limit).

## 3:30 – 4:15 · Concept 4 + Task 3.7–3.8 (LayerNorm vs BatchNorm)
- Show Task 3.7 (`torch.allclose == True`) and Task 3.8 BatchNorm comparison.
- **Explain Concept 4:** LayerNorm normalises across the `d_model` feature axis independently for each token—no batch-size dependence and unaffected by `[PAD]` tokens—whereas BatchNorm normalises across the batch dimension and breaks on variable-length padded batches or batch size 1.

## 4:15 – 5:15 · Concept 5 + Task 4 (Encoder vs Decoder & Causal Masking)
- Show **Bidirectional Attention** (`plots/bidirectional_attention.png`, Task 4.5) side-by-side with **NumPy Causal Mask** (`plots/causal_mask.png`, Task 4.6) and **GPT-2 Causal Attention** (`plots/gpt2_causal_attention.png`, Task 4.7).
- **Explain Concept 5:** Encoders (DistilBERT) are bidirectional—every token sees left and right context (`fill-mask` in Task 4.4). Decoders (GPT-2) add `-inf` above the diagonal before softmax (`np.triu(..., k=1).max() == 0`) so tokens cannot peek at future words during next-token prediction.

## 5:15 – 6:15 · Concept 6 + Task 5.4 (Cross-Attention)
- Show **T5-small Cross-Attention Heatmap** (`plots/cross_attention.png`, Task 5.4).
- **Explain Concept 6:** In encoder-decoder cross-attention, **Queries ($Q$)** come from the **decoder** and **Keys/Values ($K, V$)** come from the **encoder output**, letting the decoder align target French words with source English words (e.g., `'petite'` → `'small'`).

## 6:15 – 7:45 · Concept 7 + Tasks 5.5–5.7 & Task 6 (Inference, KV-Cache & Disadvantages)
- Show Task 5.5 (manual loop identical to `model.generate`), Task 5.6 (5-strategy decoding table), and Task 5.7 (KV-cache speed-up).
- **Explain Concept 7:** Autoregressive decoding generates one token at a time and feeds it back in; **KV-caching** reuses past Keys and Values instead of recomputing them at every step (~2× speed-up on CPU).
- Show **Task 6 Disadvantages** (`plots/truncation_accuracy.png`, `plots/time_vs_length.png`, Task 6.4 hallucinations): point out the measured accuracy drop under truncation, `18/200` reviews exceeding 512 tokens, latency growth with sequence length, and GPT-2 factual hallucinations.

## 7:45 – 8:45 · LIVE `text_toolkit()` Demo
- Scroll to a fresh code cell (or Task 6.5), type/paste a **new unseen passage** (e.g., a short movie review or news snippet), run `text_toolkit(new_passage)` live on screen, and read the sentiment, summary, and French translation outputs.
