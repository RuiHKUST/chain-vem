# Chain-VEM

Code and data for the paper

> R. Zhou, L. Zhao, C. Shen, and W. Pu, "Multi-Key Multi-Bit LLM Watermark Recovery From Mixed-Source Text," [arXiv:2612.09627](https://arxiv.org/abs/2612.09627), 2026.

A text can contain segments watermarked under several keys, interleaved with unwatermarked tokens. Given the keys, Chain-VEM recovers the multi-bit message of every key: it models the signal states of the tokens by a Markov chain shared by all keys and infers them jointly with the messages by variational EM, without hard decisions on the bits. This repository contains the decoders of the paper, the generator of the synthetic texts, the LLM-generated rewrites, and the scripts that reproduce every point of Figs. 3-10 (the message accuracies and bit error rates; the shaded bootstrap bands of the figures are not recomputed).

## Contents

| Path | What it is |
|---|---|
| `chainvem/decoders.py` | Full-Vote, Oracle, Interval-Vote, EM, VEM, Chain-VEM and the Chain-EM ablation, with the settings of the paper |
| `chainvem/synthetic.py` | Synthetic texts of the mixed-key vote model with segment persistence $\rho$ |
| `chainvem/watermark.py` | Stateless Binomial watermark: pseudorandom bits, votes, embedding step, signal states of a rewrite |
| `reproduce_synthetic.py` | Figs. 3-7 (synthetic texts) |
| `reproduce_rewrites.py` | Figs. 8-10 (LLM-generated rewrites), from the released texts |
| `generate_rewrites.py` | Generates the rewrites with a language model |
| `data/` | The 1,120 rewrites of Figs. 8-10 (token ids, generation record, messages) and the topic list |

## Decoders and notation

| Decoder | Function in `chainvem/decoders.py` | In the paper |
|---|---|---|
| Full-Vote | `full_vote` | eq. (18) |
| Oracle | `oracle` | eq. (17) |
| EM | `em` | Algorithm 1, Section IV-A |
| Interval-Vote | `interval_vote` | Algorithm 2, Section IV-B |
| VEM | `vem` | Section V-E |
| Chain-VEM | `chain_vem` | Algorithm 3, Section V |
| Chain-EM (ablation) | `chain_em` | Section VII-A |

The code uses the symbols of the paper:

| Paper | Code |
|---|---|
| votes $\boldsymbol Y$ with entries $y_{t,k,i}$ | `Y[d, k, t, i]`, shape `(D, K, n, L)` for `D` texts |
| signal states $z_t\in\{0,1,\ldots,K\}$ | `z[d, t]` |
| messages $\boldsymbol m_k\in\{0,1\}^L$ | arrays of shape `(D, K, L)` |
| $q(m_{k,i}=1)$ | `q1` |
| state marginals $g_{t,k}$, weighted votes $w_{k,i}$, $\hat n_k$, $\mu_k$, $\omega_k$ | `g`, `w`, `n_hat`, `mu`, `omega` |
| vote biases $\eta_k$, transition matrix $\boldsymbol P$, initial distribution $\boldsymbol\pi^{(1)}$ | `eta`, `P`, `pi1` |
| $I$, $R$, $(\kappa,\lambda)$, $\epsilon$, $[\eta_{\min},\eta_{\max}]$ | `ITERATIONS`, `IV_ROUNDS`, `IV_KAPPA`, `IV_LAMBDA`, `EPS`, `ETA_MIN`, `ETA_MAX` |
| segment persistence $\rho$, tokens per key $n_k$, proportion $\pi_0$ of tokens without signal | `rho`, `n_k`, `pi0` |
| segment length $S$, watermark strength $\delta$ | `S` (`segment_length` in the data), `DELTA` |
| keys 1, 2, 3 and 4 of the rewrites | `A`, `B`, `C` and `D` |

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.11, NumPy 2.4, SciPy 1.17, PyTorch 2.14 and Transformers 4.57 on a CPU. The synthetic experiments need only NumPy and SciPy. The votes of the rewrites depend on `torch.randperm` and `torch.hash_tensor`, so other PyTorch versions may change them.

## Reproducing the figures

**Synthetic texts (Figs. 3-7).** Each condition has 400 texts. The base scenario has $K=3$ keys with 256 tokens each and 10% unwatermarked tokens ($n=853$), $L=32$ bits per message, vote bias $\eta=0.093$ and segment persistence $\rho=0.9$; each experiment changes one quantity.

```bash
python reproduce_synthetic.py all          # or: iterations | persistence | length | bits | keys
```

| Experiment | Figure | Varies |
|---|---|---|
| `iterations` | Fig. 3 | number of iterations, 0 to 20 (rounds for Interval-Vote), at $\rho=0.75$ |
| `persistence` | Fig. 4 | segment persistence $\rho$ (same texts, only the token order changes) |
| `length` | Fig. 5 | text length $n$, with 128 to 512 tokens per key |
| `bits` | Fig. 6 | message length $L$, with 181 tokens per key ($n=603$) |
| `keys` | Fig. 7 | number of keys $K$, 1 to 8, with 256 tokens per key |

The whole run takes about 6 minutes on a laptop CPU and writes `results/<experiment>.csv` (message accuracy and bit error rate of every decoder, in percent). For example, at $\rho=0.75$ the message accuracy is 76.67% for Chain-VEM, 59.67% for Interval-Vote and 96.00% for the Oracle; the paper rounds these values to one decimal. In `iterations`, the row `iterations=i` gives EM, VEM, Chain-EM and Chain-VEM after $i$ iterations and Interval-Vote after $i$ rounds, and `iterations=0` is the Full-Vote start. The other experiments use the last row, i.e., 20 iterations or rounds.

**LLM-generated rewrites (Figs. 8-10).** Each text has 700 tokens: Qwen2.5-0.5B-Instruct (or another generator) writes an essay under key A, and after every run of about $S$ tokens of key A, the next $S$ tokens are rewritten under key B, C or D in turn, where $S$ is the segment length. Keys A, B, C and D are keys 1, 2, 3 and 4 of the paper. Each condition has 80 texts, one per topic.

```bash
python reproduce_rewrites.py all           # or: segments | temperature | models
```

| Experiment | Figure | Varies |
|---|---|---|
| `segments` | Fig. 8 | segment length $S$, 4 to 10 tokens (Qwen2.5-0.5B-Instruct, temperature 1.0) |
| `temperature` | Fig. 9 | generation temperature, 0.9 to 1.3 (Qwen2.5-0.5B-Instruct, $S=6$) |
| `models` | Fig. 10 | generator model (temperature 1.0, $S=6$) |

The script rebuilds the votes from the token ids with each generator's tokenizer, downloaded from the Hugging Face Hub (`meta-llama/Llama-3.2-1B` requires accepting its license there); a local copy can be given with `--tokenizer qwen0.5b=/path/to/model`. It takes under a minute and writes `results/rewrites_<experiment>.csv`. For example, with $S=6$ at temperature 1.0 the message accuracy is 85.94% for Chain-VEM, 67.81% for Chain-EM, 63.75% for Interval-Vote and 94.06% for the Oracle.

**Regenerating the rewrites.**

```bash
python generate_rewrites.py --model qwen0.5b --temperature 1.0 --segments 4,5,6,7,8,9,10 --topics 0-39,52-91 --out segments.json.gz
```

The topic list `data/topics.json` has 92 topics. The experiments use 80 of them (0-39 and 52-91); topics 40-51 were used only in pilot runs that fixed the scenario, and no result of the paper comes from them. The released texts were generated with seed 2026112102 and the same settings (`--model` in `qwen0.5b`, `qwen1.5b`, `llama1b`, `opt1.3b`; `--temperature` 0.9 to 1.3; `--segments 6` for Figs. 9 and 10). On our machine, this script regenerates them token for token, but other hardware or library versions can change the sampled tokens.

## Settings

All settings of the decoders are the constants at the top of `chainvem/decoders.py` (Section VII-A of the paper). Every iterative decoder runs 20 iterations, or rounds for Interval-Vote: $I=R=20$. Interval-Vote uses $(\kappa,\lambda)=(0.09,0.5)$. EM, VEM, Chain-EM and Chain-VEM start from the Full-Vote messages, with initial vote bias 0.08 and the biases restricted to $[\eta_{\min},\eta_{\max}]=[0.01,0.3]$. VEM and Chain-VEM start from $q(m_{k,i}=1)=\frac12+\frac12\tanh(\sum_t y_{t,k,i}/32)$, whereas EM and Chain-EM start from the Full-Vote bits. EM and VEM start from the mixing proportions $(0.05, 0.95/K, \ldots, 0.95/K)$. Chain-EM and Chain-VEM use the same vector as the fixed initial distribution $\boldsymbol\pi^{(1)}$, an initial transition matrix $\boldsymbol P$ with diagonal 0.9, and the pseudo-count $\epsilon=10^{-3}$. The algorithms in the paper may terminate once they have converged. For simplicity, this code does not test for convergence: every decoder always runs all 20 iterations or rounds, and the `iterations` experiment (Fig. 3) shows the accuracy after each of them. The Oracle knows the signal states: in the rewrites, a token carries the signal of the key that wrote it unless a rewrite changed its two-token context window (`signal_states` in `chainvem/watermark.py`).

## License

MIT License (see `LICENSE`). The pseudorandom generator in `chainvem/watermark.py` is taken from the Binomial watermark of T. Gloaguen, R. Staab, M. Vero and M. Vechev, also under the MIT License, whose notice is reproduced in that file.

## Citation

```bibtex
@misc{zhou2026chainvem,
  author = {Zhou, Rui and Zhao, Licheng and Shen, Chao and Pu, Wenqiang},
  title  = {Multi-Key Multi-Bit {LLM} Watermark Recovery From Mixed-Source Text},
  year   = {2026},
  eprint = {2612.09627},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR}
}
```
