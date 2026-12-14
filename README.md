<div align="center">

# EdgeYOLO-Compress

**Search, distill, prune and quantize YOLO detectors for real-time inference on edge devices**

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Model](https://img.shields.io/badge/model-YOLO26-orange)
![Edge](https://img.shields.io/badge/edge-Jetson%20Orin%20Nano-76B900)
![TensorRT](https://img.shields.io/badge/TensorRT-INT8-76B900)

[Pipeline](#pipeline) •
[Projects](#projects) •
[Installation](#installation) •
[Quick start](#quick-start) •
[Structure](#repository-structure) •
[Citation](#citation)

</div>

---

EdgeYOLO-Compress is a fork of [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) that adds a complete compression pipeline for edge deployment. The pipeline does not depend on any dataset: each application lives in its own folder under [`projects/`](projects/) and reuses the same tools.

## Pipeline

<p align="center">
  <img src="assets/readme/pipeline.png" width="100%" alt="Compression pipeline">
</p>

| Step | What it does | Tool |
|---|---|---|
| 1. Hyperparameter search | Sea-Horse Optimizer (SHO) tunes training hyperparameters, an alternative to the built-in evolutionary tuner | [`tools/search/`](tools/search/) |
| 2. Distillation | CrossKD + PKD from a larger teacher, usable before or after pruning | [`tools/compress/distill.py`](tools/compress/distill.py) |
| 3. Sparsity training | L1 penalty on BatchNorm scale and shift | [`tools/compress/train_sparsity.py`](tools/compress/train_sparsity.py) |
| 4. Channel pruning | Global threshold, channel counts rounded to a hardware-friendly multiple | [`tools/compress/prune.py`](tools/compress/prune.py) |
| 5. Recovery | Fine-tuning or distillation of the pruned model | [`tools/compress/`](tools/compress/) |
| 6. INT8 quantization | QAT or PTQ with NVIDIA `pytorch-quantization`, scale ties, Q/DQ ONNX export | [`tools/quantize/`](tools/quantize/) |
| 7. Evaluation | mAP on several test subsets, confidence threshold selection | [`tools/eval/`](tools/eval/) |
| 8. Deployment | TensorRT engine build, latency benchmark, DeepStream multi-stream pipeline | [`tools/deploy/`](tools/deploy/) |

The method behind each step is described in [`docs/method/`](docs/method/).

## Results

PPE detection, YOLO26n, test set, TensorRT engines at batch 1 and 960 px. The FP32 reference is the same YOLO26n with SHO hyperparameters. mAP change is relative to that reference.

| Engine | Latency (ms) | FPS | Engine size (MB) | mAP50 change |
|---|---:|---:|---:|---:|
| FP32 reference | 16.34 | 61.2 | 16.1 | – |
| **INT8, this pipeline** | **6.86** | **145.9** | **11.3** | **−0.7 %** |
| Gain | **2.4× faster** | **+138 %** | −30 % | |

In the full DeepStream system the INT8 engine sustains 121.0 FPS with one camera and 17.9 FPS per camera with eight cameras, above the 15 FPS real-time target.

## Projects

| Project | Task | Highlights | Details |
|---|---|---|---|
| **PPE detection** | 9 classes of protective equipment on construction sites | YOLO26n INT8: **2.4× faster** than FP32 (16.34 → 6.86 ms, 61 → 146 FPS); 17.9 FPS per camera with 8 cameras | [`projects/ppe/`](projects/ppe/) |
| **Waste sorting** | 3 classes of recyclable waste | Same pipeline on Kaggle notebooks | [`projects/waste/`](projects/waste/) |
| **On-device LLM** | Small language models at several quantization levels | Accuracy versus model size | [`projects/llm/`](projects/llm/) |

To add your own dataset, see [`projects/README.md`](projects/README.md#adding-a-project).

## Installation

```bash
git clone https://github.com/hopquangdo/EdgeYOLO-Compress.git
cd EdgeYOLO-Compress
uv sync            # or: pip install -e .
```

QAT, PTQ and the Q/DQ ONNX export also need CUDA and NVIDIA `pytorch-quantization`. Building and running engines needs TensorRT.

## Quick start

Run every command from the repository root. Replace `data.yaml` with any dataset in Ultralytics format.

```bash
# 1. hyperparameter search
python tools/search/experiment.py --model yolo26n.pt --data data.yaml --space optim --optimizer AdamW

# 2. sparsity training, then pruning
python tools/compress/train_sparsity.py --weights best.pt --data data.yaml --epochs 200 --sr 5e-3
python tools/compress/prune.py --weights <sparsity>/weights/last.pt --model-size n --prune-ratio 0.5 --save-dir <prune>

# 3. recovery by distillation from a larger teacher
python tools/compress/distill.py --teacher teacher.pt --student-checkpoint <prune>/yolo26_pruned.pt --data data.yaml --epochs 100

# 4. INT8 QAT and Q/DQ ONNX export
python tools/quantize/qat.py --checkpoint <recovered>/weights/best.pt --data data.yaml --epochs 20 \
    --calib-method histogram --calib-amax mse
python tools/quantize/tie_qat_scales.py --checkpoint <qat>/weights/best.pt --out-onnx model_int8.onnx

# 5. evaluation (add --no-fuse for QAT and PTQ checkpoints)
python tools/eval/eval_sets.py --name int8 --model <qat>/weights/best.pt --eval test=data.yaml --no-fuse

# 6. TensorRT engine and latency
python tools/deploy/build_engine.py --onnx model_int8.onnx
python tools/deploy/bench_engine.py runs/deploy/engines/model_int8.engine --batches 1 8
```

Each tool prints its full options with `--help`. The exact commands used in each project are in that project's folder.

## Repository Structure

```
├── ultralytics/     # Ultralytics fork: SHO in engine/sho/, QAT in qat/, distillation trainer
├── tools/           # dataset-independent CLI: search, compress, quantize, eval, deploy
├── projects/        # one folder per application: notebooks, run scripts, results
│   ├── ppe/
│   ├── waste/
│   └── llm/
├── docs/method/     # method notes for each pipeline step
├── app/             # edge (DeepStream) and cloud services, git submodule
├── data/            # DVC pointers to datasets
├── assets/          # figures used in READMEs
└── tests/
```

## Citation

If you use this repository, please cite:

```bibtex
@inproceedings{luong2026edge,
  author    = {Luong, Tam Thanh and Do, Hop Quang and Nguyen, Anh Tien and Trinh, Khanh Bao and
               Trieu, Dat Quoc and Hoang, Giang Minh and Hoang, Thang Nam},
  title     = {Edge {AI} for Real-Time Recyclable Waste Sorting in {Viet Nam}: A Practical Approach for Smart and Sustainable Cities},
  booktitle = {CIB Conferences},
  volume    = {2},
  number    = {1},
  pages     = {Article 48},
  year      = {2026},
  doi       = {10.7771/3067-4883.2206}
}

@software{jocher2023ultralytics,
  author  = {Jocher, Glenn and Qiu, Jing and Chaurasia, Ayush},
  title   = {Ultralytics {YOLO}},
  version = {8.0.0},
  year    = {2023},
  url     = {https://github.com/ultralytics/ultralytics},
  license = {AGPL-3.0}
}
```

## Acknowledgements

This work was supervised by Dr. Thang Nam Hoang at Hanoi University of Civil Engineering. It builds on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and inherits its AGPL-3.0 license.
