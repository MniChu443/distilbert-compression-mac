# DistilBERT compression on a MacBook

A DistilBERT model fine-tuned to tell whether an English sentence is positive or negative.
The goal of this project is to make it smaller and faster, and to measure how much accuracy that costs.

## Status

The baseline model and int8 quantization are done. Pruning and knowledge distillation come next, so `prune.py` and `distill.py` are still empty.

## Results

| Model | Accuracy | Parameters | File size | Latency, 1 sentence |
|---|---|---|---|---|
| DistilBERT baseline | 89.4% | 67.0 M | 267.9 MB | 6.1 ms |
| DistilBERT int8 | 88.6% | 67.0 M | 138.7 MB | 9.1 ms |

- **Accuracy:** measured on the SST-2 validation set (872 sentences).
- **Latency:** measured on the CPU of a MacBook Air M5 with one 25-token sentence, a typical length for this set. It is the median of 100 runs after 10 warm-up runs, with no other heavy programs running.

### What quantization changed

- **Size:** the file is almost 2x smaller, not 4x, because only the `Linear` layers were converted to int8. The embeddings are still float32.
- **Accuracy:** it dropped by 0.8 percentage points.
- **Speed:** on this Mac the int8 model is slower for a typical 25-token sentence (9.1 ms vs 6.1 ms). It is faster only for short ones, for example 5.2 ms vs 6.4 ms at 12 tokens. A likely reason is that PyTorch uses Apple's Accelerate library for float32 matrix multiplication, which is very fast on this chip, but I have not verified this.
- **Tool:** I used dynamic quantization (`quantize_dynamic`) with the `qnnpack` engine. PyTorch has deprecated this function and recommends `torchao` instead.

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
python quantize.py
```

`train.py` trains for two epochs, roughly 6 minutes each on a MacBook Air M5, and saves the best model to `model.pt`. `benchmark.py` loads that file and measures the baseline. `quantize.py` converts it to int8, saves `model_int8.pt` and measures both models. The training seed is not fixed, so your results may differ slightly.
