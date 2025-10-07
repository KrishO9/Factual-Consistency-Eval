# Factual Consistency eval for Reliable AI Systems


This repository provides a **blueprint** for building a **factual consistency (hallucination) Evaluator** for Large Language Models.
It goes beyond simple accuracy metrics to emphasize **rigorous, domain-specific evaluation** — a cornerstone of reliable AI systems.

The core of this project demonstrates **transfer learning** in practice — showing how to bootstrap a high-performing detector using large, out-of-domain datasets to significantly improve performance on smaller, specialized ones.

---

##  Out-of-Domain Data Boosts Performance

In real-world production, large-scale, high-quality in-domain data is often limited. This project demonstrates an effective alternative:

> **By pre-finetuning a BART-NLI model on out-of-domain Wikipedia summaries before finetuning on target news summaries, we achieve a +24% relative improvement in PR AUC.**

This approach not only delivers a stronger final model but also **accelerates convergence**, resulting in faster, more reliable systems with minimal domain-specific data.

<p align="center">
  <img src="result2.png" width="700" alt="Results">
</p>

<p align="center">
  <img src="results.png" width="700" alt="Results">
</p>

---

## Technical Deep Dive

### Hallucination as Natural Language Inference (NLI)

We frame hallucination detection as an **NLI (Natural Language Inference)** task — a well-established and interpretable setup.

* **Premise:** Original source document
* **Hypothesis:** AI-generated summary
* **Prediction Categories:**

  * `Entailment` (Label 2): Summary is factually consistent
  * `Neutral` (Label 1): Summary adds non-contradictory but unseen info
  * `Contradiction` (Label 0): Summary contradicts the source (hallucination)

To compute a **hallucination score**, we:

1. Drop the neutral logit.
2. Apply a softmax on `contradiction` and `entailment` logits.
3. Take the probability of `contradiction` as the hallucination score.

---

### 2. Model: BART for NLI

We use **`valhalla/distilbart-mnli-12-1`**, a lightweight and high-performance variant of BART pre-trained on **MNLI (Multi-Genre Natural Language Inference)**.

This makes it an ideal backbone, as it already understands **logical relationships between text pairs**, which aligns perfectly with factual consistency tasks.

---

### 3. QLoRA

To enable training on consumer or enterprise-grade GPUs, we adopt **QLoRA (Quantized Low-Rank Adaptation)**.

This reduces memory consumption by:

1. Quantizing the pre-trained model to **4-bit precision**
2. Freezing the entire base model
3. Injecting **small trainable LoRA adapters** into attention layers

Only these adapters (≈3% of total model size) are updated, achieving huge efficiency gains without sacrificing accuracy.

#### QLoRA Configuration

```python
# src/config.py
QLORA_CONFIG = {
    "r": 16,               # LoRA matrix dimension
    "lora_alpha": 32,      # Scaling factor
    "lora_dropout": 0.1,   # Dropout for LoRA layers
    "bias": "none",
    "task_type": "SEQ_CLS",
    "target_modules": ['k_proj', 'v_proj', 'q_proj', 'out_proj', 'fc1', 'fc2'],
}
```

---

## 🧩 Training Regimen

We conduct two main experiments, both using the same training setup.

### Common Hyperparameters

* **Optimizer:** Paged AdamW (8-bit)
* **Learning Rate:** 5e-5
* **Batch Size:** 16 per device
* **Gradient Accumulation:** 4 (effective batch size = 64)

### **Experiment 1: FIB-Only Finetuning**

* **Dataset:** Factual Inconsistency Benchmark (FIB, news domain)
* **Epochs:** 10

### **Experiment 2: USB Pre-finetuning + FIB Finetuning**

* **Stage 1 (Pre-finetuning):**

  * Dataset: Unified Summarization Benchmark (USB, Wikipedia domain)
  * Epochs: 3
* **Stage 2 (Finetuning):**

  * Dataset: FIB
  * Epochs: 10

---

## 🧪 Minimal Setup & Usage

Follow these steps to replicate experiments.

### 1. Environment Setup

Create two conda environments (main + data processing).

```bash
# Main environment for training and evaluation
conda create -n neval python=3.10 -y
conda activate neval
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
pip install -r requirements.txt
pip install peft==0.9.0 accelerate==0.25.0 bitsandbytes==0.42.0 transformers==4.37.2

# Data processing environment (one-time use)
conda create -n usb python=3.10 -y
conda activate usb
pip install -r usb_raw/requirements.txt
conda deactivate
```

---

### 2. Data Preparation

This script automatically downloads and processes all raw data.

```bash
conda activate neval
python scripts/prepare_data.py
```

---

### 3. Run Experiments

Execute the training pipelines.
Use `CUDA_VISIBLE_DEVICES` to select a GPU manually.

```bash
conda activate neval

# Run both experiments sequentially
TRANSFORMERS_LEGACY_CHECKPOINT_LOADING=true \
CUDA_VISIBLE_DEVICES=3 \
python main.py --experiment all
```

---

