# Part 3: Calibration-free PTQ (AdaptQuant reproduction) on Qwen3-4B

Student ID: 314511048

## Result

| PPL (WikiText-2) | Weight bits | Activation bits | Realized effective bit rate |
|---|---|---|---|
| 14.79 | 4.71 | 5.14 | 4.93 (limit 5.3) |

## 1. Environment

The course base environment: Python 3.11, `torch==2.5.1+cu121`, one NVIDIA T4 (16 GB).

```bash
python3 -m venv venv && source venv/bin/activate     # or use the provided base environment
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1+cu121
```

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

`run.sh` also runs this step. Versions are pinned to the ones we tested.

## 3. Run and evaluate

```bash
bash run.sh
```

This installs the packages, loads `Qwen/Qwen3-4B` (downloaded from Hugging Face on first use, about 8 GB),
quantizes it with the shipped `thresholds.json`, and evaluates WikiText-2 perplexity with the provided
`evaluate.py` (`load_model` and `eval_ppl_wikitext2` unchanged). It prints:

```
mode: adaptquant
ppl: 14.7937
weight_bits: 4.7095
activation_bits: 5.1436
effective_bit_rate: 4.9266
```

About 17 minutes on one T4. Logs are written to `logs/`. To use another Python, set `PYTHON=/path/to/python bash run.sh`.

Reference baselines with the same code (no thresholds needed):

```bash
python run_part3.py --mode nvfp4     # PPL 13.91, 4.5 bits
python run_part3.py --mode mxfp4     # PPL 18.64, 4.25 bits
```

## 4. Method and why it is calibration-free

- Every 16 x 32 tile of the GEMM operands (weights and activations of q/k/v/o/gate/up/down_proj) is quantized to
  MXFP4 (E2M1) or MXFP6 (E2M3), each 1 x 32 block with an E8M0 scale. A tile uses MXFP6 when
  `stat = log2(amax / rms) >= t1`, otherwise MXFP4 (MXFP8 is never selected, as in the paper).
- Weights are quantized once. Activations are quantized on every forward pass; their format is chosen from
  each tile's own statistic at run time. Rounding is round-to-nearest, ties to even.
- The 14 thresholds (7 projection types x weight/activation) in `thresholds.json` were derived **once,
  offline, on a different model (Qwen/Qwen2.5-3B)** with `derive_thresholds.py` (paper Algorithm 1) from one
  fixed 2048-token segment of the WikiText-2 *train* split. Qwen3-4B is never used to choose thresholds,
  bit allocation or any other parameter.
- lm_head and embeddings stay in fp16. All quantization is fake quantization (simulated on T4).

### Bit-rate accounting

- Weight bits: element-weighted mean over all weights of the 7 projection types; MXFP4 = 4 + 8/32 = 4.25,
  MXFP6 = 6 + 8/32 = 6.25 bits (E8M0 scale included).
- Activation bits: element-weighted mean over every quantized GEMM input seen during the evaluation.
- Effective bit rate = (weight bits + activation bits) / 2.

## 5. Reproduce the thresholds (optional)

```bash
python derive_thresholds.py --ref-model Qwen/Qwen2.5-3B --target-bits 5.3 --out thresholds.json
```

About 1 minute on a T4 after the reference model is downloaded (about 6 GB). The output matches the shipped
`thresholds.json` (its `meta` field records the reference model, corpus, target bits and slack).

## Files

| File | Purpose |
|---|---|
| `run.sh` | Entry point: install, quantize, evaluate |
| `run_part3.py` | Loads Qwen3-4B, applies quantization, evaluates PPL and bit rate |
| `mx.py` | MXFP4 / MXFP6 / NVFP4 fake quantizers, tile statistic |
| `quant_model.py` | Applies weight and activation quantization to the projection layers |
| `derive_thresholds.py` | Offline threshold derivation on the reference model |
| `thresholds.json` | The derived thresholds used for the result |
| `evaluate.py` | Provided evaluation code (unchanged) |
| `requirements.txt` | Pinned packages |
| `314511048_report.pdf` | Report |
