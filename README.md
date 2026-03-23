# AI Feynman with a Causal LLM-JEPA Backbone

This repository implements a single causal transformer for two closely related modes:

- `task_mode='jepa'` for JEPA-regularized autoregressive training
- `task_mode='symreg'` for downstream symbolic regression

The current pipeline is built around the AI Feynman dataset, SymPy-based formula canonicalization, histogram-bin numeric tokenization, a shared vocabulary, packed causal sequences, and a single-backbone transformer trained with an autoregressive loss augmented by a JEPA alignment term.

The main demo workflow is in [notebooks/02_symreg_specific_task.ipynb](notebooks/02_symreg_specific_task.ipynb).

## Repository Highlights

- SymPy-backed canonical symbolic tokenization in [src/utils/data/tokenizer.py](src/utils/data/tokenizer.py)
- Histogram-bin numeric tokenization in [src/utils/data/tokenizer.py](src/utils/data/tokenizer.py)
- Shared vocabulary construction in [src/utils/data/vocab.py](src/utils/data/vocab.py)
- Packed JEPA and symbolic-regression examples in [src/utils/data/data_loader.py](src/utils/data/data_loader.py)
- Row-level split materialization to `train/`, `val/`, and `test/` directories in [src/utils/data/data_loader.py](src/utils/data/data_loader.py)
- Standard dataset wrapper in [src/utils/data/feynman_dataset.py](src/utils/data/feynman_dataset.py)
- Joint autoregressive + JEPA loss in [src/loss/llm_jepa_loss.py](src/loss/llm_jepa_loss.py)
- Single-backbone causal transformer in [src/models/llm_jepa_transformer.py](src/models/llm_jepa_transformer.py)
- Trainer with step-based evaluation, checkpointing, best-model monitoring, and generation evaluation in [src/engine/llm_trainer.py](src/engine/llm_trainer.py)
- Inference and visualization helpers in `src/utils` and `src/utils/viz`

## Data Pipeline

### Metadata and per-file samples

Each equation has:

- a metadata row in the Excel workbook
- a corresponding sampled numeric file containing input-output rows

The preferred workflow is to materialize row-level splits on disk before training:

- `split_root/train`
- `split_root/val`
- `split_root/test`

Each split directory contains the same file names, but each file holds only that split's row subset. This keeps all formulas in every split while evaluating on unseen numeric inputs from the same closed set of equations.

### Dataset construction

At runtime, the intended construction is:

```python
train_dataset = FeynmanDataset(
    dataset_dir=split_root / 'train',
    metadata_path=str(metadata_path),
    config=tokenizer_config,
    vocab=loaded_vocab,
    task_mode='jepa',
)

val_dataset = FeynmanDataset(
    dataset_dir=split_root / 'val',
    metadata_path=str(metadata_path),
    config=tokenizer_config,
    vocab=loaded_vocab,
    task_mode='jepa',
)

test_dataset = FeynmanDataset(
    dataset_dir=split_root / 'test',
    metadata_path=str(metadata_path),
    config=tokenizer_config,
    vocab=loaded_vocab,
    task_mode='jepa',
)
```

The same construction works for `task_mode='symreg'`.

## Tokenization and Vocabulary

### Formula tokenization

The symbolic side is canonicalized with SymPy and serialized in prefix order.

The formula tokenizer:

- parses the metadata formula into SymPy
- normalizes variables to `X1..X10`
- canonicalizes operators and functions
- serializes the tree in prefix order
- wraps the sequence as `<BOS> ... <EOS>`

Canonical symbolic tokens include:

- operators: `ADD`, `MUL`, `POW`, `NEG`
- functions: `SQRT`, `EXP`, `LOG`, `SIN`, `COS`, `TAN`, `ASIN`, `ACOS`, `ATAN`, `TANH`, `ABS`
- constants: `PI`, `E`
- variables: `X1..X10`
- integers: `INT_k`

This representation is deliberately machine-oriented rather than human-readable. For example, an infix product such as `a*b*c*d` becomes nested binary prefix tokens, which is why repeated `MUL` tokens appear in raw sequences.

### Numeric tokenization

The numeric side is tokenized by histogram bins rather than decimal strings.

Default choices in the current pipeline:

- `num_bins = 64`
- `binning_strategy = 'quantile'`
- `use_shared_bins = True`
- `keep_zero_token = False`

Numeric values are scaled per equation and tokenized as:

- `BIN_0 .. BIN_63`

Field identity is preserved by explicit delimiters such as:

- `<X1> .. <X10>`
- `<Y>`

### Shared vocabulary

The shared vocabulary is constructed by [src/utils/data/vocab.py](src/utils/data/vocab.py). It includes:

- control tokens: `<PAD>`, `<BOS>`, `<EOS>`, `<SEP>`, `<MASK>`, `[PRED]`
- sample structure tokens: `<SAMPLE>`, `<SAMPLE_END>`, `<Y>`
- field markers: `<X1> .. <X10>`
- metadata tokens: `<META_K_1> .. <META_K_10>`
- canonical symbolic tokens
- integer tokens `INT_*`
- numeric bin tokens `BIN_*`

The demo notebook builds a vocabulary of size `161`.

## Packed Views

### JEPA view

JEPA examples are packed as:

```text
<BOS> sample_tokens [PRED] formula_tokens <EOS>
```

Important semantics:

- `[PRED]` lives on the numeric-input side
- each JEPA sequence must contain exactly one `[PRED]`
- formula tokens occur strictly after `[PRED]`

### Symbolic-regression view

Symbolic-regression examples are packed as:

```text
<BOS> sample_tokens <SEP> formula_tokens <EOS>
```

Important semantics:

- `<SEP>` separates the numeric prompt from the symbolic target
- the whole sequence is single-stream and causal
- labels are already aligned for next-token prediction

## JEPA Loss

The implemented loss in [src/loss/llm_jepa_loss.py](src/loss/llm_jepa_loss.py) follows the LLM-JEPA objective structure:

```math
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{AR}} + \lambda_{\text{JEPA}} \, \mathcal{L}_{\text{JEPA}}
```

where:

- $\mathcal{L}_{AR}$ is the autoregressive cross-entropy over the supervised formula region
- $\mathcal{L}_{JEPA}$ is an embedding alignment loss between the predictor state and the target state
- $\lambda_{JEPA}$ is the JEPA weight

For cosine distance, the current JEPA term is:

```math
\mathcal{L}_{\text{JEPA}} = 1 - \frac{1}{B}\sum_{i=1}^{B}
\left\langle
\frac{p_i}{\lVert p_i \rVert_2},
\frac{t_i}{\lVert t_i \rVert_2}
\right\rangle
```

where:

- $p_i$ is the predictor embedding at `[PRED]`
- $t_i$ is the target embedding at the last valid formula token
- $B$ is the batch size

The code also supports `mse` as an alternative JEPA distance.

## JEPA Mode vs Symbolic Regression Mode

Both modes use the same causal transformer backbone, but they differ in supervision and evaluation.

### JEPA mode

- input layout: `<BOS> sample_tokens [PRED] formula_tokens <EOS>`
- model output: `(logits, predictor_embedding, target_embedding)`
- training loss: autoregressive loss plus JEPA alignment loss
- evaluation: teacher-forced loss and teacher-forced token accuracy

The current transformer uses a two-pass internal JEPA forward:

- an autoregressive branch under standard causal attention for `logits`
- a JEPA branch with the additive block mask for the embeddings

This keeps formula-token prediction conditioned on the numeric input while keeping JEPA embedding extraction view-separated.

### Symbolic-regression mode

- input layout: `<BOS> sample_tokens <SEP> formula_tokens <EOS>`
- model output: `logits`
- training loss: autoregressive loss only
- evaluation: teacher-forced metrics plus prompt-only greedy generation metrics

The symbolic-regression generation metrics are:

- `sequence_exact_match`
- `generation_token_acc`
- `sequence_length_match`

## Model Used in the Demo Notebook

The demo notebook uses the same architecture for JEPA training, JEPA-initialized symbolic regression, and symbolic regression from scratch.

Current hyperparameters in [notebooks/02_symreg_specific_task.ipynb](notebooks/02_symreg_specific_task.ipynb):

- `num_layers = 6`
- `num_heads = 8`
- `embed_dim = 256`
- feedforward width `= 1024`
- `dropout = 0.1`
- `max_seq_len = 2000`
- `vocab_size = 161`
- trainable parameters `= 4,821,153`

Training setup used in the notebook:

- `batch_size = 400`
- `files_per_step = 20`
- `num_samples_per_equation = 20`
- optimizer: `AdamW`
- JEPA learning rate: `1e-4`
- symbolic-regression learning rate: `1e-5`
- scheduler: exponential decay with `gamma = 0.95`
- JEPA weight: `lambda_jepa = 1.0` in pretraining and `0` in symbolic regression
- early stopping on `val_loss`

## JEPA Pretraining Result

![JEPA Pretraining History](logs/jepa_pretraining/LLMJEPATransformer/output/pretraining_history.png)

The corresponding CSV log is:

This run trained for `114,000` optimizer steps before early stopping. At the final logged validation event:

- `val_loss = 0.0136`
- `val_ar_loss = 0.0131`
- `val_jepa_loss = 0.00049`
- `val_token_acc = 0.9926`

The JEPA branch converged cleanly and the autoregressive branch remained strong under teacher-forced evaluation.

## Symbolic Regression: Pretrained vs Scratch

![Pretrained vs Scratch Training Comparison](logs/symreg_comparison/training_comparison.png)

The model fine-tuned from JEPA converged much faster than the same architecture trained from scratch.

### JEPA-initialized symbolic regression

![JEPA-Initialized Symbolic Regression History](logs/symreg_from_jepa/LLMJEPATransformer/output/symreg_history.png)

![JEPA-Initialized Token Confusion Matrix](logs/symreg_from_jepa/LLMJEPATransformer/output/confusion_matrix.png)

![JEPA-Initialized Token Frequency Comparison](logs/symreg_from_jepa/LLMJEPATransformer/output/frequency_comparison.png)

![JEPA-Initialized Sequence Length Comparison](logs/symreg_from_jepa/LLMJEPATransformer/output/length_comparison.png)

### Symbolic regression from scratch

![Scratch Symbolic Regression History](logs/symreg_from_scratch/LLMJEPATransformer/output/symreg_history.png)

![Scratch Token Confusion Matrix](logs/symreg_from_scratch/LLMJEPATransformer/output/confusion_matrix.png)

![Scratch Token Frequency Comparison](logs/symreg_from_scratch/LLMJEPATransformer/output/frequency_comparison.png)

![Scratch Sequence Length Comparison](logs/symreg_from_scratch/LLMJEPATransformer/output/length_comparison.png)

For the fair rerun, the scratch model was also trained with a symbolic-regression learning rate of `1e-4`, matching the JEPA-pretraining optimizer scale rather than the earlier `1e-5` fine-tuning setting.

### Interpretation

What the current comparison supports:

- the pretrained and scratch runs reach very similar validation losses
- the scratch model ends up one formula ahead on test exact match, but that difference is small enough that it should be treated as noise rather than evidence of a real advantage
- there is no strong downstream case, from the current saved runs alone, that JEPA pretraining improves symbolic-regression accuracy over training from scratch

What still differs:

- the JEPA-initialized run starts from a representation learned in a separate JEPA stage
- the JEPA route therefore uses more total optimizer steps than the scratch route

That compute caveat matters. Even if the pretrained run converges quickly during the symbolic-regression stage itself, it is not a free gain because the total training budget is larger once JEPA pretraining is included.

The current evidence is therefore narrower:

- JEPA pretraining produces a stable and well-behaved pretraining objective
- the pretrained model fine-tunes cleanly
- but under a fairer scratch baseline, the final downstream symbolic-regression performance is effectively tied

That means the present repo does not yet justify a strong claim that JEPA pretraining is superior for this closed-form reconstruction task.

## Side-by-Side Wrong Predictions

| equation_id | actual_formula | pretrained_predicted_formula | scratch_predicted_formula |
| --- | --- | --- | --- |
| I.12.1 | `mu*Nn` | `X1*X2/(2*pi)` | `X1*X2/(2*pi)` |
| I.12.5 | `q2*Ef` | `X1*X2/(2*pi)` | `X1*X2/(2*pi)` |
| I.39.1 | `3/2*pr*V` | `X1*X2/(2*pi)` | `X1*X2/(2*pi)` |
| II.4.23 | `q/(4*pi*epsilon*r)` | `2*pi*X1/(X2*X3)` | `2*pi*X1/(X2*X3)` |
| II.27.18 | `epsilon*Ef**2` | `X1*X2**2/2` | `X1*X2**2/2` |
| II.34.2 | `q*v*r/2` | `X1*X2*X3` | `X1*X2*X3` |
| II.34.11 | `g_*q*B/(2*m)` | `X1*X2*X3/X4` | `X1*X2*X3/X4` |
| III.7.38 | `2*mom*B/(h/(2*pi))` | `X1*X2/(2*pi*X3)` | `X1*X2/(2*pi*X3)` |

Both models make the same wrong prediction on every listed equation. So this table should be read as evidence of shared failure modes.

## References

1. Hai Huang, Yann LeCun, and Randall Balestriero. [LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252). *arXiv preprint arXiv:2509.14252*, 2025.
2. Silviu-Marian Udrescu and Max Tegmark. [AI Feynman: a Physics-Inspired Method for Symbolic Regression](https://www.science.org/doi/full/10.1126/sciadv.aay2631). *Science advances*, 6(16):eaay2631, 2020.
3. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Lukasz Kaiser, and Illia Polosukhin. [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *Advances in Neural Information Processing Systems*, 30, 2017.
