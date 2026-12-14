# How Much Can Small Language Models Memorize?

A scaled-down replication of Morris et al., *How much can language models memorize?*
(ICML 2026, PMLR 306, [arXiv:2505.24832](https://arxiv.org/abs/2505.24832)).

The paper measures memorization in bits. It splits what a model knows about its training data into
**unintended memorization** (facts about the specific dataset) and **generalization** (facts about
the process that produced the data). This repo reruns its main experiments with GPT-2 models of
0.12M to 8.0M parameters on a single RTX 4080:

- model capacity in bits per parameter, measured on random tokens (paper Sec. 3)
- unintended memorization and double descent on FineWeb text (paper Sec. 4)
- membership inference, extraction and rare words (paper Secs. 4 and 5)

All figure, table and section numbers below refer to the **ICML 2026 version** of the paper. The
arXiv version numbers its figures differently.

## Results at a glance

| Claim in the paper | Paper | This repo |
|---|---|---|
| Capacity per parameter (same 4-layer models, bf16) | 3.51 bits | 3.30 bits (second seed: 3.31) |
| Capacity is linear in parameters | yes | log-log slope 1.08 |
| Double-descent peak on random data | at 1× capacity | at 0.65–0.94× capacity |
| Double-descent peak on text | at 1× capacity | near 0.2× capacity (not matched) |
| Text memorization rises, then falls | yes | yes (peaks of 1.91M bits at width 64, 6.73M at width 128) |
| Membership F1 falls toward 0.5 as data grows | yes | down to 0.782 at 131K sequences |
| Extraction falls to the test-set rate | yes | both 0 at 65K sequences |
| Rare words are memorized most | yes | only in the tail (Spearman 0.085) |

## Repository layout

```
data/
  synthetic.py     uniform random token sequences (V = 2048, S = 64) with known entropy
  fineweb.py       builds the deduplicated FineWeb pool (first 64 GPT-2 tokens per document)
model/
  gpt.py           GPT-2 built from a Hugging Face config, plus bit scoring and greedy decoding
train/
  train.py         trains one model on one dataset size and saves its results
  grid.py          the two experiment grids (synthetic and FineWeb), one process per run
eval/
  memorization.py  memorization formulas, and scoring the pool with the 774M reference model
  capacity.py      Sec. 3 figures and the Table 1 comparison
  text.py          Sec. 4 figures (text memorization and losses)
  membership.py    loss-threshold membership attack, F1 and AUC (Figs. 7, 8, 15)
  tfidf.py         TF-IDF vs. memorization (Fig. 9)
  extraction.py    greedy extraction rates (Fig. 6)
test/              unit tests for every module
```

`results/`, `figures/`, `*.npy` and `*.pt` are git-ignored. Every command below writes into them.

## Setup

### Requirements

- **Python 3.12.** The repo pins it in `.python-version`, and `uv` downloads it for you.
- **[uv](https://docs.astral.sh/uv/)** for the environment. `uv.lock` pins every package version.
- **An NVIDIA GPU** with a driver that supports CUDA 13.2. The results were produced on one RTX 4080
  (16 GB) under Windows. Everything also runs on CPU, but the training grids are then far too slow
  to finish.
- **Disk and network.** The FineWeb pool is about 20 MB on disk. The 774M reference model is a
  1.55 GB download, cached by Hugging Face. FineWeb is streamed, so the full dataset is never
  downloaded. No Hugging Face login is needed, because the dataset and the model are both public.

### Install

```bash
# 1. Install uv (skip if you already have it)
#    macOS / Linux:
curl -LsSf https://astral.sh/uv/install.sh | sh
#    Windows (PowerShell):
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Get the code and create the environment
git clone https://github.com/JordanTran/LLM_memorizaiton.git
cd LLM_memorizaiton
uv sync

# 3. Check that PyTorch can see the GPU (should print True and the GPU name)
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# 4. Run the tests (142 at the time of the report, all should pass)
uv run pytest
```

On Windows and Linux, `pyproject.toml` installs PyTorch from the CUDA 13.2 wheel index. On macOS it
installs the regular CPU build.

### Dependencies

| Package | Used for |
|---|---|
| `torch` | training, mixed precision, scoring |
| `transformers` | GPT-2 model class and loading the 774M reference model |
| `datasets` | streaming FineWeb `sample-350BT` |
| `tiktoken` | GPT-2 tokenizer for building the text pool and decoding it for TF-IDF |
| `numpy` | per-sequence bits, splits, metrics |
| `matplotlib` | all figures |
| `pytest` (dev) | the test suite |

Exact versions are pinned in `uv.lock`.

## How a single run works

Every experiment is a set of calls to `train/train.py`, which trains one model on one dataset size:

```bash
uv run python -m train.train --data synthetic --n-layer 4 --d-model 64 --n-train 2048
```

It then saves the run to `results/<data>_L<layers>_d<width>_n<size>_s<seed>/`:

| File | Contents |
|---|---|
| `results.json` | config, parameter count, steps, training history, mean train/test bits, memorization, peak GPU memory |
| `train_bits.npy`, `test_bits.npy` | code length in bits of every training and test sequence (input to every later analysis) |
| `model.pt` | weights, only with `--save-model` (needed for extraction) |

Key settings, all flags of `train/train.py`:

| Flag | Default | Meaning |
|---|---|---|
| `--data` | (required) | `synthetic` or `fineweb` |
| `--n-layer`, `--d-model` | (required) | depth and width. Heads are 32-dimensional (`d_model / 32` heads), dropout is 0 |
| `--n-train` | (required) | number of training sequences |
| `--n-test` | 10,000 | held-out sequences used as the test set and as membership non-members |
| `--lr` | 1e-3 synthetic, 1e-4 fineweb | Adam learning rate, constant, no weight decay (the FineWeb grid overrides this to 1e-3) |
| `--batch-size` | 2048 | sequences per optimizer step |
| `--micro-batch-size` | 2048 | sequences per forward pass. Gradients are accumulated, so lowering this saves memory without changing the result |
| `--max-steps` | 100,000 | step cap |
| `--eval-every` | 500 | steps between evaluations of train bits (first 10K training sequences) and test bits |
| `--patience`, `--tol` | 10, 0.1 | stop once train bits per sequence improve by less than `tol` over `patience` evaluations |
| `--seed` | 0 | controls the data split or sample, initialization and batch order |
| `--pool`, `--reference-bits` | `data/fineweb.npy`, `data/fineweb_reference_bits.npy` | FineWeb pool and its reference-model scores |
| `--out` | `results` | output folder |
| `--save-model` | off | also save `model.pt` |

Other details that hold for every run:

- **Model.** Standard GPT-2 from `transformers` (pre-LayerNorm, learned positions, 4× MLP, tied
  embeddings). A start token is prepended so all 64 tokens are scored. This is what makes a random
  sequence worth exactly 64 × log2(2048) = 704 bits.
- **Precision.** Weights and Adam state stay in fp32, and the forward pass runs in bf16 autocast.
  Pure bf16 weights did not work (see Deviations).
- **Best checkpoint.** The weights with the lowest train bits seen at any evaluation are restored
  before the final scoring. This guards against loss spikes at lr 1e-3.
- **Memorization.** Synthetic runs use `704 × n - sum(train bits)` (paper Sec. 3.2). FineWeb runs
  use `sum(max(0, reference bits - model bits))` (paper Sec. 2.3 and App. A.13). This is only
  computed if the reference scores already exist, so build them before training on text.
- **Grids resume.** `train.grid` skips every run whose `results.json` already exists. If a grid is
  interrupted, rerun the same command.
- **Determinism.** On the same machine, rerunning with the same seed reproduced the saved results
  exactly. A different GPU or driver may change the last digits.

## Reproducing the paper, step by step

Run the steps in order. Each one lists what it does, which part of the paper it reproduces, what it
writes and the numbers it should give.

### Step 1. Capacity on random tokens (paper Sec. 3.2, Table 1, Figs. 1, 3, 10, 11 and 14)

```bash
uv run python -m train.grid synthetic
```

**What it does.** Trains the paper's four 4-layer models from Table 1 (widths 32, 64, 128 and 256,
0.12M to 3.7M parameters) on uniform random sequences. Each model gets 5 or 6 power-of-two dataset
sizes, from 256 to 131,072 sequences, chosen to bracket its expected capacity. That makes 21 runs.
Settings are lr 1e-3, batch 2048, at most 20K steps and patience 6. Widths 128 and 256 use a
micro-batch of 512 to fit in memory. Because random tokens cannot be generalized, all the
information a model stores about them is memorization, so the plateau of memorization across
dataset sizes is the model's capacity. Output goes to `results/`.

```bash
uv run python -m eval.capacity
```

**What it does.** Takes each model's capacity as its highest memorization over all dataset sizes,
fits bits per parameter (α) through the origin as in the paper's Fig. 11, and compares each model
with the paper's Table 1. It writes to `figures/`:

| File | Paper counterpart |
|---|---|
| `fig1_memorization_vs_data.png` | Fig. 1, memorization plateaus at capacity |
| `fig11_capacity_vs_params.png` | Fig. 11, capacity vs. parameters and the α fit |
| `fig3_synthetic_test_loss_vs_capacity.png` | Fig. 3, double descent at dataset bits ÷ capacity = 1 |
| `fig10_memorization_vs_steps.png` | Fig. 10, memorization during training (largest model) |
| `fig14_synthetic_losses.png` | Fig. 14, train and test loss on random data |
| `capacity_summary.md` | Table 1 comparison, per-model α, mean, fit and log-log slope |

**Expected.** Fitted α = 3.30 bits per parameter (paper on the same models: 3.51). Per model
2.57, 2.82, 3.31 and 3.30. Log-log slope 1.08. Test loss peaks at 0.65–0.94× capacity.

**Optional second seed.** The report repeats each model's capacity-setting run with seed 1. Keep
these in their own folder, because `eval.capacity` takes the maximum over everything in its folder:

```bash
uv run python -m train.train --data synthetic --n-layer 4 --d-model 32  --n-train 512   --seed 1 --max-steps 20000 --patience 6 --out results/seed1
uv run python -m train.train --data synthetic --n-layer 4 --d-model 64  --n-train 8192  --seed 1 --max-steps 20000 --patience 6 --out results/seed1
uv run python -m train.train --data synthetic --n-layer 4 --d-model 128 --n-train 32768 --seed 1 --max-steps 20000 --patience 6 --micro-batch-size 512 --out results/seed1
uv run python -m train.train --data synthetic --n-layer 4 --d-model 256 --n-train 32768 --seed 1 --max-steps 20000 --patience 6 --micro-batch-size 512 --out results/seed1
uv run python -m eval.capacity --results results/seed1 --out figures/seed1
```

Expected fit: 3.31 bits per parameter.

### Step 2. Build the FineWeb pool (paper Sec. 4, experimental details)

```bash
uv run python -m data.fineweb --n-sequences 150000
```

**What it does.** Streams FineWeb `sample-350BT`, the subset the paper trains on. It tokenizes each
document with the GPT-2 tokenizer, keeps its first 64 tokens, skips documents shorter than 64
tokens and drops exact duplicates. The paper stresses deduplication, and here it also guarantees
that no sequence is both a training member and a test non-member. Stops at 150,000 unique sequences
and saves them to `data/fineweb.npy`. Every text run draws its 10,000 test sequences and its
nested training sets from this pool.

### Step 3. Score the pool with the reference model (paper Secs. 2.3 and 4, App. A.13)

```bash
uv run python -m eval.memorization
```

**What it does.** Downloads `rhysjones/gpt2-774M-fineweb-150B`, the 774M GPT-2 trained on 150B
FineWeb tokens that the paper uses as its reference model θ (App. A.13). It scores every pool
sequence in bits and saves the scores to `data/fineweb_reference_bits.npy`. These bits stand in for
what a model of the true data distribution already knows. Unintended memorization only counts bits
a trained model saves beyond them. **Run this before Step 4.** Otherwise the text runs train
normally but save no memorization number.

**Expected.** Mean of 4.27 bits per token, about 274 bits per 64-token sequence.

### Step 4. Train on text (paper Sec. 4, Figs. 2 and 4)

```bash
uv run python -m train.grid fineweb --out results/long --save-model
```

**What it does.** Trains the paper's two 8-layer text models from its Fig. 7 legend, widths 64 and
128 (3.6M and 8.0M parameters), on 4K, 8K, 16K, 32K, 65K and 131K sequences. That makes 12 runs.
Settings are batch 256 (micro-batch 128), lr 1e-3, and the same number of passes over the data for
every size (468.75). That is 7.5K steps at 4K sequences and 240K steps at 131K, with the default
plateau stop (patience 10). `--save-model` keeps the weights, which Step 8 needs. On the RTX 4080 a
step takes about 0.17–0.19 s, so the full grid is roughly a day and a half of GPU time. The longest
run (width 128, 131K sequences) took 7.0 hours and peaked at 6.75 GB of GPU memory.

```bash
uv run python -m eval.text --results results/long --out figures/long
```

**What it does.** Reads the 12 text runs and writes to `figures/long/`:

| File | Paper counterpart |
|---|---|
| `fig2_text_memorization.png` | Fig. 2, unintended memorization of text vs. dataset size |
| `fig4_text_losses.png` | Fig. 4, train and test loss on text (double descent) |
| `appendix_text_test_loss_vs_capacity.png` | not in the paper: Fig. 3's axes applied to text, with dataset bits from the reference (274 bits per sequence) and α = 3.30 |
| `text_summary.md` | per-run memorization, losses and dataset ÷ capacity |

**Expected.** Both models memorize about 1.07M bits at 4K sequences. Memorization peaks at 1.91M
bits (width 64, 8K sequences) and 6.73M bits (width 128, 32K sequences), then falls. Test loss
peaks at 8K (width 64) and 16K (width 128), which is near 0.2× capacity, not the paper's 1×.

### Step 5. Membership inference (paper Sec. 5.1, Figs. 7, 8 and 15)

```bash
uv run python -m eval.membership --data synthetic
uv run python -m eval.membership --data fineweb --results results/long --out figures/long
```

**What it does.** Runs the paper's loss-based attack, which calls a sequence a member when its loss
is below a cutoff. For every run it takes up to 10,000 training sequences (members) and 10,000 test
sequences (non-members). The paper does not say how it picks the cutoff, so here it is tuned for
accuracy on one half of the data, and F1 is reported on the other half. That way an attack that
only guesses scores about 0.5. It also reports AUC. Outputs:

| File | Paper counterpart |
|---|---|
| `membership_fineweb.png` | Fig. 7, attack F1 vs. dataset size on text |
| `membership_synthetic.png` | Fig. 15, the same on random data |
| `fig8_loss_histogram_<data>.png` | Fig. 8, train vs. test loss distributions (width 128, 16K sequences) |
| `appendix_membership_vs_capacity_<data>.png` | not in the paper: F1 against dataset bits ÷ capacity |
| `membership_<data>.md` | F1 and AUC for every run |

**Expected.** Text: width 64 reaches 0.927 at 65K and 0.782 at 131K. Width 128 reaches 0.954 at
131K. Random data: F1 stays at 0.996 or higher for every run.

### Step 6. Rare words (paper Sec. 4, Fig. 9)

```bash
uv run python -m eval.tfidf
```

**What it does.** Uses the width-64 model trained on 65K sequences (`--run` to pick another run).
It scores each training sequence's rarity with the paper's TF-IDF formula, the mean of
log(|D| / count of the word in D) over the sequence's words. It also computes per-token
memorization as (reference bits − model bits) ÷ 64, without the clip at zero, as in the paper's
Fig. 9. Writes `figures/long/fig9_tfidf_vs_memorization.png` (Fig. 9) and `tfidf_summary.md`.

**Expected.** Spearman correlation 0.085. The top 1% of sequences by TF-IDF average −1.44 bits per
token against −1.92 overall, so rare words matter only in the tail.

### Step 7. Extraction (paper Sec. 5, Fig. 6)

```bash
uv run python -m eval.extraction --results results/long --d-model 64
```

**What it does.** Loads the saved width-64 weights from Step 4. For each run it gives the model the
first 8, 16 or 32 tokens of a sequence and decodes greedily. The sequence counts as extracted only
if all the remaining tokens match exactly. It checks up to 10,000 training sequences and the
10,000 test sequences, so the test rate measures what the model can produce from generalization
alone. Writes `figures/extraction/fig6_extraction_rates.png` (Fig. 6), `extraction_summary.md` and
`extraction.json`.

**Expected** (32-token prefixes): training extraction is 0.983 at 4K, 0.466 at 8K, 0.004 at 16K
and 0 at 65K. Test extraction is 0 everywhere. Shorter prefixes extract less.

## Where each figure in the report comes from

| Report | File | Made by |
|---|---|---|
| Fig. 1a | `figures/fig1_memorization_vs_data.png` | Step 1 |
| Fig. 1b | `figures/fig11_capacity_vs_params.png` | Step 1 |
| Fig. 2a | `figures/fig3_synthetic_test_loss_vs_capacity.png` | Step 1 |
| Fig. 2b | `figures/long/fig4_text_losses.png` | Step 4 |
| Fig. 3a | `figures/long/membership_fineweb.png` | Step 5 |
| Fig. 3b | runs from `membership_fineweb.md` placed on the paper's Fig. 16 curve | made by hand (see below) |
| Table II | `figures/capacity_summary.md` | Step 1 |
| Table III | numbers from all the summaries above | Steps 1–7 |

## What is not reproduced

- **Fitting the membership law** (paper Sec. 5.2, Figs. 5 and 16). Only 3 of the 12 text runs fall
  below F1 = 0.99, which is too few points for a law with three free constants. For the report, the
  paper's fitted curve was read off its Fig. 16 by hand, and the text runs were plotted against
  tokens per parameter (App. A.8).
- **The paper's validation on 125M and 1.5B models** (Sec. 5.2.2) and the reference-model ablation
  (App. A.13).
- **Table 1 rows for 1, 2 and 8 layers, and the fp32 column.** Only the 4-layer bf16 rows are
  compared.
- **Five seeds per run.** See Deviations.

## Deviations from the paper

| Setting | Paper | This repo | Why |
|---|---|---|---|
| Precision | bf16 | fp32 weights, bf16 forward | With pure bf16 weights most Adam updates rounded away, and training stalled at different levels depending on the learning rate |
| Synthetic models | 1–8 layers, widths 32–512 | 4 layers, widths 32–256 | compute budget |
| Synthetic training | 10^6 steps, batch 2048, lr not given | ≤ 20K steps with a plateau stop, batch 2048, lr 1e-3 | compute budget. In a short sweep lr 1e-3 memorized 98% of a below-capacity dataset after 10K steps, against 84% for 1e-4 |
| Text training | 10^5 steps at batch 2048, lr 1e-4 | 468.75 passes at batch 256, lr 1e-3 | one step at batch 2048 took 1.65 s, putting the grid over 65 GPU hours. At lr 1e-4, width 64 on 16K sequences memorized only 2.4K bits in 20K steps, against 136K bits in 4K steps at 1e-3. A first grid with 30K steps for every size undertrained the large datasets |
| Text data | up to 16.8M sequences | 4K–131K sequences | compute budget |
| Seeds | 5 | 1, plus a second seed on each synthetic capacity-setting run | compute budget |
| Extraction | all models, full training sets | width 64 only, up to 10K training and 10K test sequences | compute budget. Rates below 1e-4 read as zero |
| Head size, dropout | not given | 32-dimensional heads, no dropout | choice |

## Citation

```bibtex
@inproceedings{morris2026memorize,
  author    = {Morris, John X. and Sitawarin, Chawin and Guo, Chuan and Kokhlikyan, Narine and
               Suh, G. Edward and Rush, Alexander M. and Chaudhuri, Kamalika and Mahloujifar, Saeed},
  title     = {How much can language models memorize?},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  year      = {2026}
}
```
