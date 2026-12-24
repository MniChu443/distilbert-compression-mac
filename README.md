# DistilBERT compression on a MacBook

A DistilBERT model fine-tuned to tell whether an English sentence is positive or negative.
The goal of this project is to make it smaller and faster, and to measure how much accuracy that costs.

## Status

The baseline model is trained and measured. Quantization, pruning and knowledge distillation come next, so `quantize.py`, `prune.py` and `distill.py` are still empty.

## Results

| Model | Accuracy | Parameters | File size | Latency, 1 sentence |
|---|---|---|---|---|
| DistilBERT baseline | 89.4% | 67.0 M | 267.9 MB | 6.1 ms |

- **Accuracy:** measured on the SST-2 validation set (872 sentences).
- **Latency:** measured on the CPU of a MacBook Air M5 with one 25-token sentence, a typical length for this set. It is the median of 100 runs after 10 warm-up runs.

### Why not the dev split?

I hold out 2,000 training examples as a dev split to choose the best epoch. The model scores 95% there, but that number is too optimistic: the SST-2 training set contains many fragments of the same sentences, and 1,785 of the 2,000 dev examples also appear inside other training examples. In the validation set it is only 2 of 872, so all reported results use the validation set.

## How to run

Training uses the Apple GPU (`mps`), so it needs a Mac with Apple silicon. Tested with Python 3.15.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
python benchmark.py
```

`train.py` trains for two epochs, roughly 6 minutes each on a MacBook Air M5, and saves the best model to `model.pt`. `benchmark.py` loads that file and prints the numbers from the table. The training seed is not fixed, so your results may differ slightly.
