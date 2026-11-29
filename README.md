# ASH-SAFE: Lightweight Volcanic Plume Segmentation with Knowledge Distillation, Boundary Supervision and Quantization

Computer Vision course project, Bina Nusantara University.

**Team members**
- Richelle Marvela - 2702208543
- Hania Nayma Zahra - 2702375683
- Stevina Dwicahya Budi - 2702240771

**Contents**
1. [Introduction](#1-introduction)
2. [About the Dataset](#2-about-the-dataset)
3. [Methods](#3-methods)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

---

## 1. Introduction

Ground-based cameras can watch a volcano continuously. A pixel-level mask of the ash plume is the first step towards estimating plume height, rise velocity and direction. The task is hard because plume boundaries are diffuse, partly transparent and easy to confuse with cloud.

Large segmentation networks cost memory and computation. We ask how far we can shrink a plume segmentation model without losing quality. A U-Net with a ResNet50 encoder is the **Teacher**, and a U-Net with a MobileNetV3-Large encoder is the **Student**.

**Research questions**
- **RQ1.** How much quality does the Student lose against the Teacher, and how much computation does it save?
- **RQ2.** Do knowledge distillation (KD) and boundary supervision improve the Student? Does it matter whether the boundary comes from the Teacher or from the ground truth?
- **RQ3.** What do FP16 and INT8 quantization cost in quality, size and speed?

We did not design a new backbone. The experiments change the training signal of the Student and the numeric precision of the trained model.

## 2. About the Dataset

**GuidedSAM-Plume, version 1** (LIRIS): <https://datasets.liris.cnrs.fr/guidedsam-plume-dataset-version1>

The raw dataset is not included in this repository. Download it from the link above and follow its terms of use.

| Property | Value |
|---|---|
| Sequences / frames | 47 / 759 |
| Volcanoes | Stromboli, Sabancaya, Sakurajima, Eyjafjallajökull |
| Task | Binary segmentation (plume, background) |
| Target annotation | Manual mask |
| Original resolutions | 4608×2592 (420 frames), 1920×1080 (328), 1440×810 (11) |
| Empty masks (no plume) | 39 after preprocessing |

### Split

Frames from one sequence look almost identical, so a random frame split would leak information. We split by **session group**: sequences that are close in capture time, share a name pattern or show a near-identical scene stay in the same split.

| Volcano | Sequences | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Stromboli | 19 | 285 | 66 | 69 |
| Sabancaya | 17 | 159 | 30 | 22 |
| Sakurajima | 10 | 81 | 20 | 16 |
| Eyjafjallajökull | 1 | 0 | 0 | 11 |
| **Total frames** | **47** | **525** | **116** | **118** |
| Empty frames | | 27 | 6 | 6 |

Eyjafjallajökull has one sequence only, so it appears in the test split as an unseen site.

### Preprocessing and augmentation
- Letterbox to 512×512 with the aspect ratio preserved (bilinear for images, nearest neighbour for masks).
- Masks binarized with threshold 127, because the raw manual masks contain gray values.
- ImageNet mean and standard deviation normalization.
- Training augmentation: horizontal flip (p=0.5), rotation up to ±10°, scale 0.95 to 1.05, brightness and contrast 0.85 to 1.15.

![Visual validation of preprocessed samples](results_preprocess_v2/visual_validation/sheet_01.png)

## 3. Methods

### 3.1 Research procedure
1. Dataset audit and validation (notebooks 01 and 02).
2. Preprocessing and session-group split (notebook 03).
3. Teacher and Student training, feature ablation and KD experiments, three seeds each (notebook 04).
4. Model selection on the validation split with rules fixed in advance.
5. One test evaluation, quantization, ONNX export and benchmarks (notebook 05).
6. Follow-up experiments on the validation split (notebook 06).

### 3.2 Architectures

Both models are U-Nets with ImageNet-pretrained encoders and the same decoder design.

| Component | Teacher | Student |
|---|---|---|
| Encoder | ResNet50 | MobileNetV3-Large |
| Encoder channels at stride 2/4/8/16/32 | 64 / 256 / 512 / 1024 / 2048 | 16 / 24 / 40 / 112 / 960 |
| Decoder channels | 256 / 128 / 64 / 32 / 16 | same |
| Output | 1×1 convolution, sigmoid, threshold 0.5 | same |
| Parameters | 68.22 M | 14.32 M |
| GFLOPs at 512×512 | 93.18 | 22.10 |
| FP32 weight size (the saved Student file is 54.9 MB) | 260.5 MB | 54.7 MB |

Each decoder stage uses a 2×2 transposed convolution, concatenates the encoder feature of the same resolution (none in the last stage) and applies two 3×3 convolutions with batch normalization and ReLU.

### 3.3 Loss functions

Segmentation loss for every model:

```
L_seg = 0.5 · BCE(z_s, y) + 0.5 · SoftDiceLoss(sigmoid(z_s), y)
```

Knowledge distillation from a frozen Teacher (temperature T=4):

```
L_KD = T² · BCE(sigmoid(z_s / T), sigmoid(z_t / T))
```

Boundary operator (morphological gradient with 3×3 max pooling) and boundary losses:

```
B(x)  = clip(maxpool3(x) + maxpool3(−x), 0, 1)
L_b,G = BCE(B(p_s), B(y))      ground-truth boundary
L_b,T = BCE(B(p_s), B(p_t))    Teacher boundary
```

Here `z` are logits, `p` probabilities, `y` the ground-truth mask, `s` the Student and `t` the Teacher.

### 3.4 Experiments

| ID | Model | Training signal |
|---|---|---|
| T1 | Teacher | `L_seg` |
| E2 | Student baseline | `L_seg` |
| E3 | Student with depth-wise separable decoder | `L_seg` |
| E4 | Student with a Sobel and Laplacian-of-Gaussian branch | `L_seg` |
| E4c | Control for E4, the extra branch receives RGB | `L_seg` |
| K1 | Student with standard KD | `L_seg + 0.5 L_KD` |
| K2 | Student with Boundary-Aware KD | `L_seg + 0.5 L_KD + 0.25 L_b,T + 0.25 L_b,G` |
| K3 | Student with ground-truth boundary only | `L_seg + 0.25 L_b,G` |
| K3b | Student with KD and ground-truth boundary | `L_seg + 0.5 L_KD + 0.25 L_b,G` |

### 3.5 Training configuration
AdamW (learning rate 1e-4, weight decay 1e-4), batch size 4, at most 50 epochs, early stopping with patience 10 on validation Dice, mixed precision, seeds 42, 43 and 44. Main hardware: NVIDIA RTX 4060 Laptop GPU (8 GB), PyTorch 2.5.1.

### 3.6 Metrics
- **Dice, IoU, precision, recall:** averaged over frames with a non-empty ground truth.
- **Boundary F1 (BF1):** agreement between predicted and true boundaries with a 2 pixel tolerance.
- **Empty-frame false-positive rate:** share of empty frames where the model predicts any plume pixel.
- **Efficiency:** parameters, FLOPs, file size, median latency.
- **Statistics:** mean ± standard deviation over seeds; bootstrap over the 7 test session groups for paired differences.

### 3.7 Compression
- **FP16:** half-precision weights.
- **INT8 (default):** PyTorch FX static quantization, `fbgemm` backend, 32 calibration frames.
- **INT8 (decoder only):** the MobileNetV3 encoder stays in FP32. We added this variant after the default INT8 failed.
- **ONNX:** opset 17, run with ONNX Runtime on the CPU.

## 4. Performance Analysis

### 4.1 Test results (118 frames, mean ± SD over 3 seeds)

| Model | Dice | IoU | BF1 | Precision | Recall | Empty-frame FP rate |
|---|---|---|---|---|---|---|
| T1 Teacher | 0.761 ± 0.063 | 0.654 ± 0.078 | 0.712 ± 0.119 | 0.780 | 0.798 | 0.39 |
| E2 Student baseline | 0.743 ± 0.023 | 0.636 ± 0.025 | 0.688 ± 0.034 | 0.733 | 0.832 | 0.89 |
| K1 Standard KD | 0.728 ± 0.004 | 0.624 ± 0.011 | 0.665 ± 0.033 | 0.704 | 0.850 | 0.67 |
| K2 Boundary-Aware KD | 0.736 ± 0.006 | 0.633 ± 0.009 | 0.679 ± 0.011 | 0.738 | 0.807 | 0.61 |
| K3 GT boundary only | 0.741 ± 0.014 | 0.641 ± 0.014 | 0.710 ± 0.009 | 0.766 | 0.809 | 0.61 |
| K3b KD + GT boundary | 0.756 ± 0.019 | 0.657 ± 0.027 | 0.712 ± 0.042 | 0.769 | 0.820 | 0.33 |

**Selected model: K3.** The selection rule used validation BF1 and was fixed before the test evaluation. K3b scores higher on test but did not win on validation, so we report it as exploratory.

### 4.2 Findings

**RQ1. Teacher against Student.** The Student keeps 97.6% of the Teacher's test Dice with 4.8 times fewer parameters and 4.2 times fewer FLOPs. The Dice difference (+0.018, 95% interval −0.018 to 0.081) includes zero.

**RQ2. Distillation and boundary supervision.** Standard KD (K1) and Boundary-Aware KD (K2) did not improve on the baseline E2. The ground-truth boundary gave better boundary agreement than the Teacher boundary: K2 minus K3 in BF1 is −0.031 (95% interval −0.049 to −0.002). This is a negative result for our first idea, Boundary-Aware KD, and we report it as measured.

**Feature ablation (validation).** The depth-wise separable decoder (E3) matched the mean Dice of E2 with fewer FLOPs but varied more between seeds. The handcrafted edge branch (E4) did not beat E2.

![Validation Dice curves](results/training_analysis/figures/fig02_val_dice_curves.png)
![Validation boundary F1 curves](results/training_analysis/figures/fig04_val_bf1_curves.png)
![Model size against Dice](results/training_analysis/figures/fig08_model_size_vs_dice.png)

### 4.3 Qualitative results

![Qualitative comparison on test frames](results/final_evaluation/qualitative_results/qualitative_comparison_test_with_K3.png)

All models agree on large plumes. Diffuse, backlit plumes and cloudy empty frames remain difficult.

![Per-volcano test results](results/final_evaluation/figures/per_volcano_test.png)

### 4.4 Compression (RQ3, K3 and the other Student arms)

| Format | File size | Effect on test Dice |
|---|---|---|
| FP32 | 54.9 MB | reference |
| FP16 | 27.5 MB | change of at most 0.0005 |
| INT8 default | 14.2 MB | fails (Dice 0.07 to 0.33) |
| INT8 decoder only | 22.2 MB | loss of 0.002 to 0.011 |

The default INT8 conversion finishes without an error, so only the accuracy check reveals the failure. Keeping the encoder in FP32 restores the quality.

For K3, ONNX Runtime on the CPU took 48.3 ms per frame (median) against 138.5 ms with PyTorch in the same benchmark. We measured on a laptop. **These are not edge-device measurements.**

### 4.5 Follow-up experiments (notebook 06, validation split only)

Six seeds (42 to 47), K3 against K3b. These results do not touch the test split and do not change the model selection above.

| Question | Result (mean validation Dice / BF1) |
|---|---|
| Six seeds, GT-boundary weight 0.25 | K3 0.686 / 0.665, K3b 0.680 / 0.649 |
| Best GT-boundary weight for K3b | 0.50 gives 0.701 / 0.665 |
| Smaller KD weight (T=4, KD=0.10) | 0.688 / 0.660 |

The combination of GT-boundary weight 0.50 and KD weight 0.10 has not been tested. Seeds 45 to 47 ran in a different environment from seeds 42 to 44.

### 4.6 Limitations
- Three seeds in the main study and seven test session groups, so the intervals are wide.
- Stromboli dominates the test split (69 of 118 frames).
- Loss weights and temperature were not tuned in the main study.
- The split relies partly on file times and visual similarity, so it is not proven leakage-free.
- Most manual masks are JPEG-compressed, and diffuse boundaries are subjective to annotate.
- No physical edge device and no TensorRT test.

## 5. Coding

### 5.1 Repository structure

| Path | Content |
|---|---|
| [`01_dataset_audit (2).ipynb`](01_dataset_audit%20%282%29.ipynb) | Dataset audit |
| [`02_data_validation.ipynb`](02_data_validation.ipynb) | Data validation |
| [`03_preprocessing_v2_final.ipynb`](03_preprocessing_v2_final.ipynb) | Session-group split, letterbox, masks, metadata |
| [`04_ashsafe_training_ablation_kd.ipynb`](04_ashsafe_training_ablation_kd.ipynb) | Teacher, Student, feature ablation, KD experiments, selection |
| [`05_ashsafe_evaluation_compression_edge.ipynb`](05_ashsafe_evaluation_compression_edge.ipynb) | Test evaluation, FP16 / INT8, ONNX, benchmarks |
| [`06_gt_boundary_followup.ipynb`](06_gt_boundary_followup.ipynb) | Follow-up on six seeds, boundary weight and KD parameters |
| [`preproc_v2/`](preproc_v2/) | Preprocessing scripts |
| [`experiments/`](experiments/) | Configurations, histories, logs and decisions of the 27 main runs |
| [`results/`](results/) | Audit results, training analysis, final evaluation tables and figures |
| [`results_preprocess_v2/`](results_preprocess_v2/) | Preprocessing validation sheets |
| [`requirements.txt`](requirements.txt) | Python dependencies |

### 5.2 Setup
1. Install Python 3.11 (the version we used for the main runs) and create a virtual environment.
2. Install PyTorch for your hardware from <https://pytorch.org>.
3. Run `pip install -r requirements.txt`.
4. Download the dataset and place the folder `GuidedSAM-Plume_Dataset/` in the project root.
5. Open the notebooks with `jupyter lab`. Internet is needed once to download the ImageNet weights.

### 5.3 How to run
1. **Notebook 03** creates the preprocessed data. Copy the raw dataset with its file modification times, because the session grouping uses them.
2. **Notebook 04** trains the models. Check `RUN_MODE` in the configuration cell: `smoke_test` verifies the pipeline without real training, and a full run of 27 experiments takes about 10 GPU-hours on an RTX 4060 laptop GPU.
3. **Notebook 05** evaluates the test split and runs compression, ONNX export and benchmarks. It needs the checkpoints from notebook 04.
4. **Notebook 06** shows the follow-up tables in its saved outputs.

### 5.4 What is not in the repository
- The raw and preprocessed dataset.
- Model weights (`.pth`, `.onnx`), which exceed the GitHub file size limit. Retrain with notebook 04 to recreate them.
- Run folders and the helper script of the notebook 06 experiments. Its tables are stored in the notebook outputs.

### 5.5 Reproducibility
Seeds are fixed, and every checkpoint stores hashes of the preprocessing configuration, manifest and split. The same pipeline gives comparable numbers, but not bit-identical results across GPUs, drivers and library versions. Compare results between machines only when the printed split fingerprint matches.
