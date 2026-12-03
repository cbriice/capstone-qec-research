# Recurrent transformers: time without a time feature (2026-12-03)

**Why we looked:** with a normalized time feature $t/t_{\max}$, the model wins on the rounds it was trained on but its per-round LER goes up past the training range. Without the feature it is worse everywhere and still goes up with $r$. Goal: keep a transformer, but get time information without an explicit feature.

## Sources

**Primary (read in full or in part):**
- AlphaQubit 1, `research_papers/alphaqubit_1.pdf` §2, §A.4
- [2601.09921](https://arxiv.org/html/2601.09921): recurrent transformer for parallel window decoding (Jan 2026)
- [2610.24077](https://arxiv.org/html/2610.24077v1): round-token transformer (RTT), App. F (Oct 2026)
- [2512.07737](https://arxiv.org/html/2512.07737): AlphaQubit 2

**Background, general sequence models (only abstracts read):**
- [2611.29171](https://arxiv.org/abs/2611.29171): what makes recurrence generalize across lengths
- [2609.33144](https://arxiv.org/html/2609.33144v1): looped transformers and the length they can generalize to
- [Recurrent Looped Transformer](https://yifanzhang-pro.github.io/recurrent-looped-tranformer/)

Reliability: the AQ1 details are verified against the PDF. For 2601.09921 and 2610.24077 the architecture details come from a model-written summary of the pages, so check the appendices before implementing.

## Design options

### AQ1 recurrent syndrome transformer (recommended)
- **State:** one vector per stabilizer, $D_n \in \mathbb{R}^{(d^2-1)\times d_{\text{model}}}$.
- **Update each cycle:** $D_n = \mathrm{SyndromeTransformer}^{\times 3}\big(0.707\,(D_{n-1} + S_n)\big)$, where $S_n$ is the embedding of that cycle's stabilizers.
- **Attention:** only across stabilizers within one cycle, plus a learned spatial attention bias for each stabilizer pair $(i,j)$.
- **Time:** there is no time feature. Time is implicit in the recurrence. The only time-related inputs are a stabilizer-index embedding and a separate final-round embedding.
- **Readout:** scatter the final state onto the 2D grid, project to the data qubits, then pool along the rows or columns of the logical.
- **Result:** trained on ≤25 cycles, holds its accuracy to ≥100 000 cycles.
- **Cost:** compute and memory per round are fixed, which suits streaming on the FPGA. Training must backpropagate through all $r$ rounds.

### 2601.09921 (the same core, run in windows)
- The update block ("RNNCore") is the AQ1 design: 3 transformer layers, no gating.
- Positional encoding is sinusoidal over the stabilizer index only (space, not time).
- Decodes in parallel windows of $b + c + b$ rounds (buffer, core, buffer).
- Claims per-round LER is roughly flat. Size about 4.6M parameters, d = 3–7.

### RTT, 2610.24077 (attention over rounds, no recurrence)
- **Tokens:** one token per round.
- **Attention:** causal over earlier rounds, with keys and values cached.
- **Time:** two signals that work at any length:
  - a relative bias on the round gap, $\beta_h(j-t)$;
  - a clipped start embedding with index $\min(i,4)$.
- **Readout:** running averages of the token features.
- **Results:** trained at $r=20$; nothing reported beyond that.
- **Cost:** the KV cache grows with $r$ unless windowed. 6.8M parameters at d = 3.

### AQ2 (hybrid)
- Alternates gated recurrent layers (Griffin-style) with spatial transformer layers.
- The real-time variant uses 128 channels.

## Takeaways for our pipeline
- Time features that work at any length are relative ($\Delta t$ bias) or clipped distances to a boundary ($\min(t,k)$). A fraction $t/t_{\max}$ is neither.
- `Decoder.forward` mean-pools over all $r(d^2-1)$ tokens. This dilutes a fixed number of relevant events as $r$ grows, whatever the time encoding. Recurrence removes the problem.
- 2611.29171 (general sequence models, not QEC): recurrence alone doesn't guarantee generalizing to longer inputs, and absolute positional encodings limit it.
