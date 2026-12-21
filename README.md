# MiniGPT

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow 2.19](https://img.shields.io/badge/TensorFlow-2.19-FF6F00?logo=tensorflow&logoColor=white)
![Decoder-only Transformer](https://img.shields.io/badge/Transformer-decoder--only-5353A8)

A small GPT-style language model built from scratch with TensorFlow. Train a decoder-only Transformer on TinyStories, inspect the attention calculations, and generate text one word at a time.

[Quick start](#installation--usage) · [Architecture](#architecture) · [Results](#results--evaluation) · [Notebook](MIniGPT.ipynb)

## Introduction

I built MiniGPT to understand what happens between a text prompt and the next predicted word. The project keeps the math visible, from the first embedding lookup to the final vocabulary scores. The notebook demonstrates memorization on ten stories. The Python training script scales the same architecture to the full local CSV using mini-batches.

## Key features

- **Custom Transformer blocks** built with `tf.Module`, trainable `tf.Variable` matrices, and TensorFlow operations. Keras supplies dropout and the Adam optimizer.
- **Multi-head self-attention** with explicit query, key, value, and output projections, a numerically stable softmax, and causal and padding masks during training.
- **Weight tying** between the token embedding table and the output projection.
- **Custom training loop** with `tf.GradientTape`, gradient clipping, and metrics that ignore padding.
- **Text generation** with greedy decoding, temperature sampling, and optional top-k filtering.

## Architecture

```mermaid
flowchart TD
    A["Token IDs"] --> B["Token + position embeddings"]
    B --> C["Dropout"]
    subgraph block["Decoder block × 4"]
        D["Layer norm"] --> E["8-head self-attention"]
        E --> F["Dropout + residual"]
        F --> G["Layer norm"]
        G --> H["Feed-forward · 128 → 512 → 128 · GELU"]
        H --> I["Dropout + residual"]
        F --> I
    end
    C --> D
    C --> F
    I --> J["Final layer norm"]
    J --> K["Project with transposed token embeddings"]
    K --> L["38,487 logits per position"]
```

Each block normalizes its input before attention and again before the feed-forward network. The two skip connections add each sublayer’s input back to its output. All four blocks preserve the same 128-dimensional representation at each position.

## How it works

1. **Tokenize.** Lowercase the text and split on whitespace. Punctuation stays attached, so `spot.` and `spot` have different IDs.
2. **Shift the targets.** Each input word predicts the word immediately after it. The first story starts like this.

   | Position | 1 | 2 | 3 | 4 |
   | --- | --- | --- | --- | --- |
   | Input | spot. | spot | saw | the |
   | Target | spot | saw | the | shiny |

3. **Embed.** Add a learned token vector and a learned position vector for each ID.
4. **Attend.** Each head computes `softmax(QKᵀ / √16) V`. During training, the mask sets scores for future words and padded keys to negative infinity before softmax.
5. **Predict.** Multiply the final hidden states by the transposed token embedding table. Training scores every non-padding target. Generation uses the last position, excludes `<PAD>`, appends one token, and repeats using up to the checkpoint’s context length.

## Model configuration

These values apply to [training/train.py](training/train.py) with the bundled CSV. Vocabulary size and context length determine the sizes of both embedding tables and therefore the parameter count.

| Setting | Default |
| --- | --- |
| Trainable parameters | 5,825,152 |
| Vocabulary | 38,486 word forms + `<PAD>` (ID 38,486) |
| Context length | 840 tokens, derived from the longest shifted sequence |
| Decoder blocks | 4 |
| Embedding width | 128 |
| Attention | 8 heads × 16 dimensions |
| Feed-forward network | 128 → 512 → 128 with GELU |
| Dropout | 0.1 |
| Objective | Masked sparse softmax cross-entropy |
| Optimizer | Adam, learning rate 0.001, β₁ 0.9, β₂ 0.999, ε 1e-8 |
| Gradient clipping | Global norm of 1.0 |
| Training | 300 epochs, 1,832 mini-batches of 12 sequences per epoch |
| TensorFlow seed | 42 |

## Dataset

MiniGPT uses **TinyStories**, downloaded from Kaggle. [Eldan and Li (2023)](https://arxiv.org/abs/2305.07759) describe how they created this synthetic collection of short stories for studying small language models. The local [`data/Input.csv`](data/Input.csv) contains **21,990 stories** in one `text` column.

[training/dataset.py](training/dataset.py) builds a sorted vocabulary from all rows, reserves the final ID for padding, and skips sequences shorter than two tokens. All 21,990 rows qualify. After shifting the targets, it right-pads inputs and targets to the longest sequence, producing two tensors of shape `[21990, 840]`.

[training/train.py](training/train.py) processes consecutive groups of 12 in file order. Each step builds a fresh causal and padding mask of shape `[12, 840, 840]`. Only complete batches run, so **21,984 stories** contribute to each epoch. The last six contribute to the vocabulary but never receive a training step.

## Installation & usage

Run commands from the repository root. The examples use Python 3.12 and the package versions used for the results below.

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then install the dependencies.

```bash
python -m pip install tensorflow==2.19.0 pandas==3.0.3
```

### Train from scratch

The repository has two training paths. Both save to the same filenames in `saved_models/`. Back up any existing weights and tokenizer together before starting another run.

```bash
python -c "from pathlib import Path; Path('saved_models').mkdir(exist_ok=True)"
```

**Mini-batch training on the full CSV.** In [training/dataset.py](training/dataset.py), change `pd.read_csv("MAIN/data/Input.csv")` to `pd.read_csv("data/Input.csv")` to match this repository’s layout. Then run the module from the root.

```bash
python -m training.train
```

The script reports mean batch loss and accuracy every epoch. It also prints perplexity at epoch 1, every 25 epochs thereafter, and at epoch 300. It saves the model and tokenizer after the final epoch.

> [!NOTE]
> A single batch produces `[12, 840, 38487]` logits, about 1.45 GiB in float32 before gradients and other activations. Reduce `Batch_size` in [training/train.py](training/train.py) if memory is limited.

**Ten-story walkthrough.** For a smaller experiment, run [MIniGPT.ipynb](MIniGPT.ipynb) in order through the checkpoint save cell. The notebook reads `data/Input.csv` directly and trains on the first ten rows in one batch.

```bash
python -m pip install jupyterlab
python -m jupyterlab MIniGPT.ipynb
```

### Generate text

After training, verify that `saved_models/` contains `tokenizer.json` and both `minigpt_weights` files from the same run. No trained weights are bundled.

```bash
python -m generation.generate
```

Enter `Spot. Spot saw` at the prompt. The program prints the prompt followed by 50 new tokens at temperature 0.2. Press **Ctrl+C** to exit. Unknown words are skipped, and a prompt with no recognized words raises an error.

To experiment with decoding, edit the `generate(...)` call at the bottom of [generation/generate.py](generation/generate.py). Set `temperature=0` for greedy decoding or try `temperature=0.8, top_k=10` to sample among the ten highest-scoring tokens.

## Results & evaluation

**Mini-batch training.** No results are recorded for the current 21,990-row configuration. The script averages the masked loss and accuracy of each batch with equal weight, then computes perplexity as `exp(epoch_loss)`. There is no held-out evaluation split.

### Earlier ten-story experiment

The curve and table below come from the previous full-batch setup, which the notebook still uses. That model had 876,288 parameters, a vocabulary of 430 tokens, and a context length of 234. The curve shows one 300-epoch training run.

```mermaid
xychart-beta
    title "Training cross-entropy"
    x-axis "Epoch" [1, 26, 51, 76, 101, 126, 151, 176, 201, 226, 251, 276, 300]
    y-axis "Loss" 0 --> 6.5
    line [6.07290, 3.53836, 1.70481, 0.68035, 0.25541, 0.11824, 0.07530, 0.05787, 0.04524, 0.04175, 0.03875, 0.03190, 0.02992]
```

| Measurement | Cross-entropy ↓ | Token accuracy ↑ | Perplexity ↓ |
| --- | ---: | ---: | ---: |
| Fresh run, epoch 1 | 6.07290 | 0.29% | 433.937 |
| Fresh run, epoch 101 | 0.25541 | 99.20% | 1.291 |
| Fresh run, epoch 300 | 0.02992 | 99.35% | 1.030 |
| Earlier checkpoint, dropout off | 0.02183 | 99.35% | 1.022 |

All measurements use the same **1,383 non-padding training targets**. Accuracy counts positions where the highest-scoring word matches the target. Perplexity is `exp(loss)`. The last row evaluates the separately saved checkpoint with causal and padding masks. No validation or test scores are available.

### Generated text

Given `Spot. Spot saw`, the earlier ten-story checkpoint produced this continuation with greedy decoding (`temperature=0`, 20 new tokens).

> the shiny car and said, "wow, kitty, your car is so bright and clean!" kitty smiled and replied, "thank you,

All 20 words match the first training story after lowercasing. This is a useful check that the model learned the sequence. The high training accuracy tells us little about how well it will continue an unfamiliar story.

## Project structure

```text
MiniGPT/
├── MIniGPT.ipynb             # End-to-end notebook
├── data/
│   └── Input.csv             # Story corpus
├── tokenizer/
│   ├── __init__.py
│   └── tokenizer.py          # Vocabulary, encoding, padding, JSON storage
├── models/
│   ├── embeddings.py         # Learned token and position tables
│   ├── attention.py          # Head splitting, masking, softmax, projections
│   ├── transformer_block.py  # Layer norm, GELU, feed-forward and residuals
│   └── minigpt.py            # Decoder stack and tied output projection
├── training/
│   ├── dataset.py            # Shifted inputs and targets
│   ├── loss.py               # Masked loss and token accuracy
│   └── train.py              # Masks, optimization and checkpoint writing
├── generation/
│   └── generate.py           # Checkpoint loading and interactive sampling
└── saved_models/             # Generated during training
    ├── tokenizer.json        # Token mappings and context length
    ├── minigpt_weights.index
    └── minigpt_weights.data-00000-of-00001
```

## Limitations & future improvements

| Current limitation | Next improvement |
| --- | --- |
| No held-out split | Split by story before building the vocabulary and track validation loss and perplexity. |
| Unknown words disappear and punctuation creates separate vocabulary entries | Add an unknown token or train a subword tokenizer. |
| Generation omits the causal mask used in training, so earlier positions can attend to later words in the prompt | Apply the same causal mask when recomputing the prefix during decoding. |
| Global padding wastes memory on short stories | Group similar lengths and pad within each batch. |
| Fixed ordering excludes the same six stories every epoch | Shuffle each epoch and process the final partial batch. |
| Generation recomputes the entire context at each step | Cache attention keys and values for incremental decoding. |

## References & license

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) covers scaled dot-product attention and the Transformer architecture.
- Press and Wolf, [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) (2017) explains weight tying.
- TensorFlow documents [`tf.Module`](https://www.tensorflow.org/api_docs/python/tf/Module) for organizing variables and [`tf.GradientTape`](https://www.tensorflow.org/api_docs/python/tf/GradientTape) for automatic differentiation.

**License** — No project license is included. Confirm the code, dataset, and checkpoint permissions before reuse or redistribution.
