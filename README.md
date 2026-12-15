# Practical Report 6 (PR 6) — Opening the Transformer: Attention, Encoder, Decoder and Inference with Pretrained Models

**Institute:** Red & White Skill Education  
**Subject:** Deep Learning  
**Deliverables:** `DL_PR6.ipynb`, `DL_PR6.html`, `DL_PR6_Prath_Udhnawala_11120.mp4`, `plots/`, `requirements.txt`, and `README.md`.

---

## Pretrained Models Used

No models are trained or fine-tuned in this project; instead, we inspect, mathematically verify, and benchmark pretrained models across all three Transformer families from the Hugging Face Hub:

| Hugging Face Model ID                             | Architecture Family | Layers / Heads / Dim                                | Used For                                                                                                                                                                   |
| ------------------------------------------------- | ------------------- | --------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only        | 6 layers, 12 heads, 768 dim (~66.96M params)        | Sentiment pipeline, tokenizer & anatomy inspection, attention weight verification (`np.allclose`), positional embeddings, LayerNorm, IMDB evaluation, latency benchmarking |
| `distilbert-base-uncased`                         | Encoder-only        | 6 layers, 12 heads, 768 dim                         | Bidirectional `fill-mask` inference                                                                                                                                        |
| `gpt2`                                            | Decoder-only        | 12 layers, 12 heads, 768 dim (~124M params)         | Causal mask verification (`np.triu < 1e-6`), manual greedy autoregressive loop, decoding strategies, KV-cache timing, hallucination check                                  |
| `t5-small`                                        | Encoder-decoder     | 6 encoder + 6 decoder layers, 8 heads (~60M params) | English-to-French translation, paragraph summarisation, cross-attention alignment heatmap, `text_toolkit()`                                                                |

---

## Core Concepts Explained

### 1. Self-Attention & Scaled Dot-Product Attention

Self-attention converts every token representation into three vectors: a **Query ($Q$)** representing what information a token seeks, a **Key ($K$)** representing what it offers, and a **Value ($V$)** representing the content it passes on. Attention weights are computed as $\text{softmax}(QK^T / \sqrt{d_k})$ and multiplied by $V$, processing the entire sequence in parallel rather than sequentially like an RNN. Scaling by $1/\sqrt{d_k}$ is critical: as $d_k$ increases (e.g., from `4` to `256`), unscaled dot products grow in standard deviation (`2.035` → `16.078`), pushing softmax into saturation (`avg max probability = 0.8947`, `entropy = 0.2849`) where gradients vanish. Our NumPy implementation matched DistilBERT Layer 0 Head 0 with a maximum absolute difference of **`4.805e-08`** (`np.allclose == True`).

### 2. Multi-Head Attention

A single attention matrix can only emphasize one dominant token relationship per step. Multi-head attention splits $d_{\text{model}}$ into $h$ subspaces (in DistilBERT, $768 = 12 \times 64$) with independent $Q, K, V$ linear projections per head, then concatenates all heads and mixes them with an output projection at roughly the same total compute cost. Inspecting `"The animal did not cross the street because it was too tired."` across DistilBERT's layers reveals genuine specialisation—for instance, **Layer 2 Head 3** links `"it"` strongly to `"animal"` (`0.60`), while **Layer 3 Head 9** (`0.66` on `[SEP]`) and **Layer 0 Head 7** (`0.40` on `[CLS]`) act as separator and global anchor heads.

### 3. Positional Encoding

Because self-attention is permutation-equivariant (shuffling input rows in Task 2.5 simply shuffled the output rows with max difference `2.22e-16`), Transformers require explicit positional signals. Sinusoidal positional encoding assigns each position a unique multi-frequency sine/cosine wave signature, turning identical word vectors at positions `3` and `20` from cosine similarity `1.0000` down to `0.8803`. By contrast, DistilBERT and BERT learn a fixed `512 × 768` position-embedding table (`embeddings.position_embeddings.weight`), which directly explains their 512-token context limit (whereas T5 uses relative position biases).

### 4. Layer Normalization

Layer Normalization normalises activations across the **feature dimension independently for each token** ($\mu, \sigma^2$ over `d_model = 768`), followed by learnable scale ($\gamma$) and shift ($\beta$) parameters. Unlike Batch Normalization—which normalises across the batch dimension and breaks at batch size `1` or with variable-length `[PAD]` tokens—LayerNorm behaves identically regardless of batch size or padding. Our NumPy LayerNorm matched `torch.nn.LayerNorm(8)` within `3.58e-07` (`torch.allclose == True`).

### 5. Masked (Causal) Self-Attention & Bidirectional Encoders

Encoder-only models like DistilBERT use **bidirectional self-attention**, letting every token attend both backward and forward (confirmed by `fill-mask` and non-zero weights above the diagonal: `0.3991`). Autoregressive decoders like GPT-2 cannot allow tokens to peek at future words, so they apply a **causal mask** by adding $-\infty$ above the diagonal before softmax so future attention weights become strictly zero (`np.triu(attn, k=1).max() == 0.0 < 1e-6`). Separately, **padding masks** zero out `[PAD]` key columns (`max weight on [PAD] = 0.0`) in batched variable-length inputs.

### 6. Cross-Attention

In an encoder-decoder architecture (`t5-small`), the decoder includes a **cross-attention** sub-layer between masked self-attention and the feed-forward network. Here, **Queries ($Q$)** originate from the decoder's hidden states while **Keys ($K$) and Values ($V$)** come from the encoder's output representations, allowing the decoder to read the entire encoded source sentence while generating each target token—analogous to Luong attention without RNNs. Plotting T5-small's last-layer cross-attention for `"translate English to French: The house is small."` → `"La maison est petite."` shows clear content alignments such as `'petite'` → `'small'` (`0.265`) and `'maison'` → `'house'` (`0.256` among content tokens).

### 7. Transformer Inference & KV-Caching

Decoder inference is **autoregressive**: the model predicts one token at a time, appends it to the prompt, and feeds the extended sequence back in (verified by matching a 20-step manual loop identically with `gpt2_model.generate(..., do_sample=False)`). Decoding hyperparameters control the fluency-diversity trade-off: greedy/beam search favour high-probability continuations, temperature sharpens (`0.7`) or flattens (`1.5`) logits, and top-$k$/top-$p$ sampling trims low-probability noise. Because past tokens' Key and Value projections do not change across steps, enabling **`use_cache=True`** yielded a **`2.19x` CPU speed-up** (`2.395s` vs `5.253s` for 100 new tokens).

---

## Visualisations (`/plots`)

| Plot                                                             | Caption                                                                                                                                                                                             |
| ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ![Scaled Dot-Product Attention](plots/attention_scratch.png)     | **Task 2.2 — NumPy Scaled Dot-Product Attention (4×4):** Attention weights computed from scratch in NumPy; every row sums cleanly to `1.0`.                                                         |
| ![DistilBERT Multi-Head Attention](plots/attention_heads.png)    | **Task 3.2 — DistilBERT Real Attention Heads (2×3 Grid):** Diverse head specialisations across layers, including coreference (`Layer 2 Head 3`: `"it"` → `"animal"`) and `[CLS]`/`[SEP]` anchoring. |
| ![Sinusoidal Positional Encoding](plots/positional_encoding.png) | **Task 3.4 — Sinusoidal Positional Encoding (50 × 128):** Multi-frequency sine/cosine patterns giving each token index a unique representation.                                                     |
| ![Causal Mask](plots/causal_mask.png)                            | **Task 4.6 — NumPy Causal Self-Attention Mask (6×6):** Adding $-\infty$ above the diagonal before softmax forces a strictly lower-triangular attention matrix.                                      |
| ![T5 Cross-Attention](plots/cross_attention.png)                 | **Task 5.4 — T5-small Cross-Attention Alignment:** Decoder output tokens (French) attending to encoder input tokens (English), e.g., `'petite'` aligning with `'small'`.                            |
| ![Truncation vs Accuracy](plots/truncation_accuracy.png)         | **Task 6.2 — IMDB Accuracy & Eval Time vs Truncation Length:** Accuracy drops from `87.0%` (`512` tokens) to `75.0%` (`64` tokens) as context is cut.                                               |
| ![Latency vs Length](plots/time_vs_length.png)                   | **Task 6.3 — Single Forward-Pass CPU Latency vs Sequence Length:** Wall-clock time grows from `14.65 ms` (32 tokens) to `141.73 ms` (512 tokens).                                                   |

_(Additional diagnostic figures saved in `plots/`: `head_entropy.png`, `learned_position_similarity.png`, `parameter_distribution.png`, `bidirectional_attention.png`, `gpt2_causal_attention.png`, and `confusion_matrix.png`.)_

---

## Evaluation Results (200 IMDB Reviews, Zero-Shot)

Evaluated `distilbert-base-uncased-finetuned-sst-2-english` (fine-tuned on SST-2, **zero-shot** on 200 shuffled reviews from `stanfordnlp/imdb` `test` split, `seed=42`, `max_length=512`, `batch_size=16`):

| Metric               | Score                                                 |
| -------------------- | ----------------------------------------------------- |
| **Accuracy**         | `0.8700` (87.0%)                                      |
| **Precision**        | `0.8889`                                              |
| **Recall**           | `0.8333`                                              |
| **F1-Score**         | `0.8602`                                              |
| **Confusion Matrix** | `[[94, 10], [16, 80]]` (`TN=94, FP=10, FN=16, TP=80`) |
| **Runtime (CPU)**    | `23.06s`                                              |

---

## Measured Disadvantages in Practice

1. **Fixed Context Window, Truncation Loss & Sequence-Length Cost (Tasks 6.2 & 6.3):**
   - Truncating IMDB reviews from `512` → `256` → `128` → `64` tokens reduced accuracy from **`87.0%`** (`23.06s`) → **`84.0%`** (`11.27s`) → **`77.5%`** (`5.57s`) → **`75.0%`** (`2.99s`).
   - Even at DistilBERT's maximum `512`-token window, **`18 / 200` reviews (`9.0%`)** exceeded `512` tokens (up to **`1,453` tokens**) and lost trailing text.
   - Single forward-pass CPU latency grew from **`14.65 ms`** (`32` tokens) to **`141.73 ms`** (`512` tokens)—a `9.7×` slowdown over a `16×` length increase, reflecting linear projection overhead at short lengths alongside the underlying $O(n^2)$ attention scaling that constrains context windows.

2. **Factual Hallucination in Generative Decoders (Task 6.4):**
   - Greedy decoding on `gpt2` (`max_new_tokens=30`) produced **`3 / 3` wrong** completions on factual prompts (`"The capital of Australia is"` → coal producer claim; `"The author of the novel Pride and Prejudice is"` → National Security Council member; `"The inventor of the telephone was"` → John D. Rockefeller), demonstrating that pretrained language models optimise token plausibility rather than factual truth.

---

## Mini Application (`text_toolkit`)

`text_toolkit(text)` combines **DistilBERT** (sentiment label + confidence score) and **T5-small** (abstractive summary + French translation), gracefully handling empty inputs (`status="empty_input"`) and inputs exceeding 512 tokens (`status="truncated"` with token count diagnostics). Tested on a product review (`POSITIVE`, `0.9996`), a news paragraph (`POSITIVE`, `0.9783`), and a Transformer study passage (`POSITIVE`, `0.9978`), plus edge-case inputs.

---

## Video

<video controls width="640" height="360">
  <source src="DL_PR6_Prath_Udhnawala_11120.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>

---

## Repository Structure & Reproduction

```text
.
├── DL_PR6.ipynb                         # Complete executed notebook (Tasks 1–6)
├── DL_PR6.html                          # HTML export of the executed notebook
├── DL_PR6_Prath_Udhnawala_11120.mp4     # Walkthrough video placeholder (5–10 min Face PiP + screen)
├── requirements.txt                     # Exact pinned Python library versions
├── README.md                            # Project documentation, results & video preview
└── plots/                               # All 13 generated figures (incl. 7 required rubric plots)
    ├── attention_scratch.png
    ├── attention_heads.png
    ├── head_entropy.png
    ├── positional_encoding.png
    ├── learned_position_similarity.png
    ├── parameter_distribution.png
    ├── bidirectional_attention.png
    ├── causal_mask.png
    ├── gpt2_causal_attention.png
    ├── cross_attention.png
    ├── confusion_matrix.png
    ├── truncation_accuracy.png
    └── time_vs_length.png
```

To reproduce locally:

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace DL_PR6.ipynb
jupyter nbconvert --to html DL_PR6.ipynb
```
