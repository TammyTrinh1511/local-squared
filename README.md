# local-squared (local²)

A small LLM running on your own GPU searches for backprop-free learning
rules, with energy on the scoreboard.

The two "locals":

- **Local learning.** Every block of the network learns from its own loss.
  No gradient is passed between blocks.
- **Local-first agent.** The LLM that proposes new rules runs on the same
  machine. No cloud API is called, and the client refuses non-local endpoints
  by default.

## The question

> For the same compute and energy, does a small local LLM find a better local
> learning rule than random search or Bayesian optimization?

Either answer is a result. The repository is built so that the answer can be
trusted: all searchers share one trainer, one budget, one acceptance rule and
one cost meter, and differ only in how they propose the next candidate.

## How it works

```mermaid
flowchart LR
    LLM["Local LLM<br/>proposes rule.py"] --> V["Validator<br/>static check + smoke run"]
    V --> T["Trainer<br/>fixed time budget"]
    B["Random / TPE<br/>baselines"] -.-> T
    T --> M["Meters<br/>accuracy, Wh, peak memory"]
    M --> R{"Beats the best by<br/>more than the noise?"}
    R -- "yes, on two seeds" --> K["Keep"]
    R -- "no" --> D["Revert"]
    K --> L[("trials.jsonl")]
    D --> L
    L -- "history" --> LLM
```

One pass through the loop is one trial:

1. **Propose.** The LLM reads the brief (`program.md`), the current best rule
   and the outcome of recent trials, including its own failures. It answers
   with a one-line hypothesis and a complete new `rule.py`.
2. **Validate.** A static check and a three-step smoke run reject broken
   code before it costs a training run.
3. **Train.** The frozen harness trains a small network for a fixed number
   of seconds.
4. **Measure.** Validation accuracy, GPU energy and peak memory are logged,
   together with the time and energy the LLM itself used.
5. **Keep or revert.** A rule is kept only if it beats the incumbent by more
   than the seed-to-seed noise, confirmed on a second seed.

### A rule is one function

```python
def block_loss(l, h, y, aux, ctx):
    """Return one scalar loss for block l, given its output h and labels y."""
```

The harness calls it once per block, backpropagates the result inside that
block only, and frees the graph. The input of every block is detached, so a
rule cannot send gradient across a block boundary whatever it computes.
`tests/test_locality.py` proves this by walking the autograd graph. The full
contract is in [`rules/README.md`](rules/README.md).

## Quick start (CPU, a few minutes)

```bash
pip install -r requirements.txt
python -m pytest -q                       # 55 tests, no GPU or download needed

# every hand-written rule on the 8x8 digits bundled with scikit-learn
python -m harness.baselines --dataset digits --arch mlp --budget 3 --out runs/digits.jsonl

# the full agent loop with a scripted stand-in for the LLM
python -m agent.loop --run runs/mock --llm-model mock --trials 5 \
    --dataset digits --arch mlp --budget 3
```

## Full experiment (one or two T4 GPUs)

[`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb) runs everything on
Kaggle's free two-T4 runtime: the LLM on GPU 0, training on GPU 1.

```bash
# 1. hand-written rules against backprop
python -m harness.baselines --dataset cifar10 --budget 120 --seeds 0 1 2 --device cuda:1

# 2. the agent (Ollama serving on GPU 0)
python -m agent.loop --run runs/agent --llm-model qwen2.5-coder:7b --llm-gpu 0 \
    --device cuda:1 --budget 120 --trials 60

# 3. the two non-LLM searchers, same budget
python -m search.run --method random --device cuda:1 --budget 120 --trials 60
python -m search.run --method tpe    --device cuda:1 --budget 120 --trials 60

# 4. fresh seeds and the test set, then tables and figures
python -m search.final --device cuda:1 --budget 120
python -m report.make_report
```

Every loop appends to a log after each trial and continues from it when the
same command is run again, so a session that times out loses one trial at
most.

Any server with an OpenAI-compatible endpoint works (`--llm-url`), so the
model is a command-line choice. Set `OLLAMA_CONTEXT_LENGTH=16384` when
starting Ollama: its default context window on small GPUs is too short for
the prompt.

## What makes the comparison fair

| Risk | What the code does |
|---|---|
| A rule quietly uses backprop | Block inputs are detached by the harness; tested on the autograd graph |
| A lucky seed looks like progress | Margin = seed-to-seed spread of the starting rule; second seed before accepting |
| The best-of-many score is optimistic | `search.final` retrains each winner on unseen seeds |
| Tuning on the test set | Searchers only see validation accuracy; the test set is scored once at the end |
| The LLM's cost is hidden | Its time and GPU energy are metered and charged to the agent |
| Searchers get different treatment | Agent, random and TPE call the same `search/ratchet.py` and start from the same rule |
| Broken proposals are free | Smoke runs and crashes are charged at full wall-clock time |

## Hand-written rules

| File | Idea | Reference |
|---|---|---|
| `bp` (built in) | End-to-end backprop, the non-local reference | |
| `rules/local_ce.py` | A linear classifier on every block | Belilovsky et al. 2019; Nøkland & Eidnes 2019 |
| `rules/predsim.py` | Local classifier + similarity matching | Nøkland & Eidnes 2019 |
| `rules/ff_channel.py` | Forward-Forward goodness on class-wise channel groups | Hinton 2022; Papachristodoulou et al. 2024 |
| `rules/dfa.py` | Output error through fixed random feedback | Nøkland 2016 |
| `rules/composite.py` | Weighted mix of the above, searched by random/TPE | |

## Results

Not filled in yet. `python -m report.make_report` writes
`report/out/results.md` with three tables (hand-written rules, search
summary, final comparison) and two figures (search curve, baselines). Paste
them here, and state the setup next to them: GPU, dataset, budget per run,
trials per searcher, model and quantization.

## Limitations

- Energy is GPU board power only. CPU and RAM are not counted.
- Runs are limited by time, so they are not bit-for-bit reproducible. The
  noise margin and the multi-seed final evaluation exist for that reason.
- The static check is a guard rail against mistakes, not a security sandbox.
  Run the agent on a disposable machine such as a Kaggle or Colab session.
- All rules here are supervised. Self-supervised local rules such as CLAPP
  need two views of each input and a different readout protocol.
- `predsim` is simplified from the paper, and `dfa` pays for a second
  forward pass per step (see the docstrings).
- One small network, one dataset. A rule found here may not transfer.

## Repository layout

```
harness/     frozen: data, model, trainer, meters, baseline table
rules/       hand-written rules and the contract
agent/       LLM client, prompt, validator, search loop
search/      shared acceptance rule, random and TPE search, final evaluation
report/      tables and figures
tests/       locality, rules, validator, search loops, meters
notebooks/   kaggle_run.ipynb
program.md   the agent's brief; edit it to steer the search
```

## References

- A. Nøkland. Direct feedback alignment provides learning in deep neural networks. NeurIPS 2016.
- E. Belilovsky, M. Eickenberg, E. Oyallon. Greedy layerwise learning can scale to ImageNet. ICML 2019.
- A. Nøkland, L. H. Eidnes. Training neural networks with local error signals. ICML 2019.
- G. Hinton. The Forward-Forward algorithm: some preliminary investigations. arXiv:2212.13345, 2022.
- A. Papachristodoulou, C. Kyrkou, S. Timotheou, T. Theocharides. Convolutional channel-wise competitive learning for the Forward-Forward algorithm. AAAI 2024. arXiv:2312.12668.
- B. Illing, J. Ventura, G. Bellec, W. Gerstner. Local plasticity rules can learn deep representations using self-supervised contrastive predictions. NeurIPS 2021.
- Wu, Delrocq, Gerstner, Bellec. Can local learning match self-supervised backpropagation? ICML 2026. arXiv:2601.21683.
- A. Karpathy. autoresearch. github.com/karpathy/autoresearch, 2026. The fixed time budget and single editable file follow its design.
