# Labels for rolling-window decoding: both logicals, per-round flips, and why windows double-fire (2026-11-30)

Code: `code/pipeline/generate_dual_memory_data.py` (`make_dual_circuit`, `--per-round`). All numbers here are at d=3, from Stim 1.16 + PyMatching. Labels follow `carson-qubit-indexing`: d0–d8, X0–X3, Z0–Z3; X_L = X_d0 X_d3 X_d6, Z_L = Z_d0 Z_d1 Z_d2.

## 1. Notation

- **Faults:** e ∈ F₂^M, independent, P(e_j = 1) = p_j. Fault j is a Pauli F_j at one spacetime location. The environment picks e.
- **Detectors:** s = H′e, as in `mwpm_gap_derivation.md` §2.
- **Frame:** E(τ) is the Pauli on the data at time τ, made of every fault before τ pushed through the noiseless circuit up to τ. Signs are ignored.
- **⟨A, B⟩ ∈ F₂:** 1 if the Paulis A and B anticommute, 0 if they commute.
- **Frame-flip bit of a logical P at cut τ:** f_P(τ) = ⟨E(τ), P⟩. This is linear in e:

  f_P(τ) = Σ_j e_j ⟨F_j pushed to τ, P⟩   (faults after τ contribute 0)

## 2. Why a memory experiment gives only one label

- In `memory_z`, the label is the parity of the final Z readout of d0 d1 d2. Since the data start in |0⟩^9, a +1 eigenstate of Z_L, this equals f_{Z_L}(end).
- An X_L label would need X_L's value at the end as well. But {X_L, Z_L} = 0: no state is an eigenstate of both, so at most one of them can be deterministic. Stim only accepts deterministic observables, so a readout can never produce both labels.
- The label we actually want is not the logical's *value* but whether the noise flipped it:

  L_P = f_P(τ₁) ⊕ f_P(τ₀)

  This is defined for P = X_L and P = Z_L at the same time, on the same e. Hardware can't observe it; in simulation, Stim computes it from e.

## 3. Pauli-target observables

- `OBSERVABLE_INCLUDE(k) X_d0 X_d3 X_d6` placed at cut τ adds f_{X_L}(τ) into observable k. One include at τ₀ and one at τ₁ give L_k = f(τ₁) ⊕ f(τ₀).
- **Faults before τ₀ cancel** only if P at τ₀ and P at τ₁ are linked by the noiseless circuit (P is *conserved* between the cuts). That is the determinism check Stim runs when it builds the DEM.
- **Why X_L is conserved across one round, if the cuts sit between rounds:**
  - X-check CNOTs (control = ancilla, target = data) leave X on the data unchanged.
  - Z-check CNOTs (control = data, target = ancilla) map X_d → X_d X_a. X_L overlaps each Z-check on an even number of qubits, so the X_a factors cancel in pairs:

    | Z-check | ∩ {d0, d3, d6} |
    |---|---|
    | Z0 {d3, d6} | 2 |
    | Z1 {d4, d5, d7, d8} | 0 |
    | Z2 {d0, d1, d3, d4} | 2 |
    | Z3 {d2, d5} | 0 |

  - A cut partway through the CNOT schedule leaves unpaired ancilla factors. That's why every cut sits right after a round's `MR`.

## 4. Time boundaries: naive dual labels had distance 1; a noiseless MPP fixes it

- **Which first/last detectors `memory_z` has:**
  - Start: the reset puts the data in |0⟩^9, so the Z-checks are known and get layer-0 detectors. The X-checks are random and get none.
  - End: the Z readout lets you recompute only the Z-checks, so the final detectors are Z only.
- **Worked example (Stim-verified):** a Z_d0 during the last round, after X0 has interacted with d0.
  - d0 is in only one X-check, X0 {d0, d1}.
  - X0 has already interacted with d0 this round, there's no later X measurement, and a Z readout can't see Z errors. So s = 0.
  - d0 ∈ X_L, so the X_L label flips.
  - One fault flips the label with no detection: **distance 1**. In that naive circuit, X_L's error rate was 8.5% against 3.0% for `memory_x`.
- **Fix:** a noiseless `MPP` of all 8 checks at the start and end, which gives these detector layers:
  - Layer 0: m₁ ⊕ m_MPP,start
  - Layer t, for 1 ≤ t ≤ r−1: m_{t+1} ⊕ m_t
  - Layer r: m_MPP,end ⊕ m_r

  Now the Z_d0 above fires X0 at layer r. `shortest_graphlike_error` gives (Z_L, X_L) = (3, 3) at d=3 and (5, 5) at d=5.
- **Cost:**
  - The noiseless boundary isn't physical, and it lowers the block error rate: d=3, r=5, p=5e-3 gives 2.2% / 2.5% against 2.7% / 3.1% for the separate memory experiments.
  - The change is a per-block constant (the A in the ε fit, `mwpm_headroom.md`), not a per-round one, so it doesn't bias ε at long r.
  - Layers 0 and r now have 8 tokens each, not 4.

## 5. Per-round labels, and why they add up to the block label

- **Cuts:** τ₀ is the start MPP; τ_t is just after round t's `MR`.
- **Label for round t:** ℓ_t = f_P(τ_t) ⊕ f_P(τ_{t−1}). Stored as `obs[:, 2(t−1)]` for Z_L and `obs[:, 2(t−1)+1]` for X_L.
- **They telescope:** ⊕_{t=1}^{r} ℓ_t = f_P(τ_r) ⊕ f_P(τ₀) = L_block, exactly, on every shot, because every intermediate f appears twice. Statistical check, raw rates at d=3, r=10, p=5e-3: XOR of per-round labels 0.2179 / 0.2188, block circuit 0.2188 / 0.2194.
- **Layer t is shared by two rounds:** a fault in round t is detected at layer t−1 (seen by round t's measurement) and/or at layer t (first seen by round t+1). So events at layer t can belong to ℓ_t or to ℓ_{t+1}.

## 6. Per-round labels can't be read off the syndrome

- **Definition:** a label λ is *syndrome-determined* if H′e = H′e′ ⇒ λe = λe′. Equivalently, no g = e ⊕ e′ ∈ ker H′ has λg = 1. The weight of the lightest such g is λ's distance.
- **Block label:** its lightest invisible g is a logical operator of weight d = 3. Two equally likely explanations first appear at ⌈d/2⌉ = 2 faults, so the error rate is O(p²). That is why ε ∝ p².
- **Per-round label:** its lightest invisible g has weight **2**, for every t (Stim `shortest_graphlike_error`).
- **Worked example (Stim-verified, p=1e-3):** a lone detection {X0 at layer 2}, i.e. X0's round-3 result differs from round 2. It has two explanations:

  | | fault | when | DEM p | flips |
  |---|---|---|---|---|
  | e | Z_d0 | round 2 CNOTs, after X0 touched d0 (ticks 10–12, cut τ₂ at tick 14) | 3.33e-4 | ℓ₂ |
  | e′ | Z_d0 | round-3 data noise (tick 15), or round 3 before X0 touches d0 (tick 17) | 4.67e-4 | ℓ₃ |

  - The syndromes match because d0 is in no other X-check, so only X0's round-3 measurement sees either fault.
  - g = e ⊕ e′ has H′g = 0 and ℓ₂g = ℓ₃g = 1, while L_block g = ℓ₂ ⊕ ℓ₃ = 0.
- **This holds for any choice of cuts.** Every check measures once per round. A cut is a single point in time, so it always falls between two consecutive measurements of some check, and faults on either side of the cut in that gap are indistinguishable.
- **Bayes floor:** for this syndrome, P(ℓ₂ = 1 | s) = 3.33 / (3.33 + 4.67) = 0.42, so any decoder gets ℓ₂ (or ℓ₃) wrong at least 42% of the time here. Single-fault ambiguous events like this happen at rate Θ(p) per cut, so per-round label error is Θ(p), while ε = Θ(p²).
- **Measured (MWPM sees the whole 10-round block, 1M shots):**

  | p | per-round disagreement, middle rounds | first/last rounds | per-round label rate | ε |
  |---|---|---|---|---|
  | 1e-3 | 8.25e-3 | 4.22e-3 | 5.68e-3 | 2.17e-4 |
  | 2e-3 | 1.66e-2 | 8.70e-3 | 1.14e-2 | 8.45e-4 |
  | 5e-3 | 4.13e-2 | 2.31e-2 | 2.80e-2 | 4.95e-3 |

  - Disagreement grows linearly: ×2.0 and ×5.0 for p ×2 and ×5. ε grows quadratically: ×3.9 and ×22.8.
  - The first and last rounds have half the disagreement because they have one noisy cut instead of two; the other cut is the perfect MPP. That puts the floor at about 4.1p per noisy cut. At p=1e-3 that's about 19× ε.
  - Disagreement is higher than the label rate itself: MWPM's choice of round is its own fixed rule applied to s, while Stim's is where the fault physically happened. Per-round labels are a convention, not information in the syndrome.

## 7. Why a rolling window double-fires

- **Setup:** each step commits ĉ_t, its guess for ℓ_t, and the run outputs L̂ = ⊕_t ĉ_t. The block answer is right iff the number of per-round mistakes is even.
- **At a seam event** exactly one of ℓ_t, ℓ_{t+1} is 1, so the run needs ĉ_t ⊕ ĉ_{t+1} = 1. If the two steps make independent threshold decisions on posteriors near ½ (0.42 / 0.58 above), any difference in what they see, or any model approximation error, makes both fire (double fire) or neither (miss). Each seam event then fails with probability Θ(1), so the per-round failure is Θ(p) ≫ ε.
- **In general:** ⊕_t argmax P(ℓ_t | ·) ≠ argmax P(⊕_t ℓ_t | s). The block-optimal answer needs the joint distribution, and taking per-round marginals separately loses the anticorrelation between ℓ_t and ℓ_{t+1} at seams.
- **Three separate failure sources.** Your empty-round scenario is B: after eviction the evidence W_t fired on is still in view, but W_{t+1} doesn't know W_t fired. A and C are the other two.

  | | cause | fix |
  |---|---|---|
  | A. Label noise | training on Stim's per-round labels: target has a Θ(p) floor, posterior stuck near ½ at seams | train on the block label through the rollout (§8); the model picks its own rule for which round gets an event |
  | B. Left edge | a window without the older layer sees half of an event that spans layers t−1 and t (e.g. a round-t measurement error) and can't tell it from a new fault | a past buffer of ≥1 layer, or state carried from the previous step |
  | C. Right edge | a fault in the newest round may be a measurement error that only the next layer resolves | a future buffer (lookahead) of b_f rounds; adds b_f rounds of latency |

- **State isn't strictly required.** A stateless window works if it has a past buffer and decides which round gets each event using only evidence that both neighbouring windows can see. Window layout: commit 1 round, with b_p past rounds and b_f future rounds, so k = b_p + 1 + b_f. Committing the oldest round means b_p = 0, so B applies; committing the newest means b_f = 0, so C applies.
- **Classical template:** sliding-window matching commits a correction ĉ on the commit region and passes the residual syndrome s ⊕ H′ĉ forward on the boundary layer. That's at most 8 bits at d=3, and it's exactly the state a stateful window would need to carry.

## 8. Training through the rollout: the soft-XOR loss

- **Derivation.** Treat the step outputs as independent Bernoullis, ĉ_t ~ Bern(q_t). Then:
  - E[(−1)^{ĉ_t}] = 1 − 2q_t
  - (−1)^{⊕ĉ_t} = Π_t (−1)^{ĉ_t}
  - Independence gives E[(−1)^{⊕ĉ_t}] = Π_t (1 − 2q_t), so

  Q = P(⊕_t ĉ_t = 1) = ½ (1 − Π_t (1 − 2q_t)),   loss = BCE(Q, L_block)

  This is the same identity as LER(r) = ½(1 − (1 − 2ε)^r): block failure is the parity of independent per-round failures.
- **Gradient:** ∂Q/∂q_t = Π_{u≠t} (1 − 2q_u).
  - If some q_u = ½, every other step's gradient is 0: one uncertain step blocks learning everywhere.
  - If the other steps are confident and near 0, the product ≈ 1 and the loss behaves like per-step BCE.
  - **It penalizes double-firing.** Two steps, target 1:
    - q₂ → 1 gives Q → 1 − q₃, so q₃ is pushed to 0.
    - q₂ → 0 gives Q → q₃, so q₃ is pushed to 1.

    Either rule works. But q₃ can only follow q₂'s choice if the rule is computable from what step 3 sees (§7 B, C).
- **Training vs inference mismatch:** training uses Q, which assumes independence. Inference thresholds each q_t and XORs the results. The two agree only as q_t → {0, 1}. Open question.
- **Alternative:** a recurrent state h_t = f(h_{t−1}, layer_t) with a single readout after the last round, which is AlphaQubit 1's structure (`alphaqubit_1.pdf`, Methods). It never needs per-round attribution and trains on the block label directly.

## 9. Open decisions

- Window layout: (b_p, b_f) with k = b_p + 1 + b_f. b_f is the latency in rounds.
- Carry-over: past buffer only, committed parity bit, residual-syndrome-like state, or a recurrent h_t.
- Loss: soft-XOR over the rollout vs. recurrent with a final readout only.
- Per-round labels (`--per-round`): use them only for diagnostics (which rounds the mistakes cluster in), not as training targets.
