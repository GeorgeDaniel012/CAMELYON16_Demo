# CAMELYON16 Tech-Demo: Lymph Node Metastasis Detection

Interactive deep learning demo inspired by the JAMA 2017 benchmark study:

> **Bejnordi BE, Veta M, Johannes van Diest P, et al.** *Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer.* **JAMA.** 2017;318(22):2199–2210. [PubMed 29234806](https://pubmed.ncbi.nlm.nih.gov/29234806/)

## Overview

In the original **CAMELYON16** challenge, Whole Slide Images (WSIs) of H&E-stained sentinel lymph node sections are gigapixel-scale (1–3 GB per slide). Top-performing pipelines follow a 3-stage architecture:

1. **Tissue Segmentation (Background Filtering):** Remove white glass-slide background so the CNN only evaluates histological tissue.
2. **Patch-Level Classification (CNN):** Run a convolutional neural network over 96×96 px patches via a sliding window to predict the probability of metastatic tumor cells per patch, producing a spatial probability heatmap.
3. **Slide/Region-Level Aggregation:** Derive slide-level diagnostic metrics (maximum probability, percentage of suspicious tissue area, top suspicious regions) and produce a verdict (*Normal* vs. *Metastasis Suspected*).

This demo implements the full 3-stage pipeline using modern **PyTorch**, **timm**, and **Streamlit**, powered by pretrained **PatchCamelyon (PCam)** models from the **TIA Toolbox** (University of Warwick) hosted on Hugging Face (`1aurent/resnet50.tiatoolbox-pcam`, `1aurent/resnet34.tiatoolbox-pcam`, `1aurent/resnet18.tiatoolbox-pcam`).

## Project Structure

```text
CAMELYON16_Demo/
├── app.py              # Streamlit interactive web interface
├── inference.py        # Tissue mask, sliding-window GPU inference & heatmap generation
├── requirements.txt    # Python dependencies
├── samples/            # Real PatchCamelyon (PCam) test patches & H&E micrographs
├── docs/               # Course presentation slides (Presentation_ACI.pptx)
└── README.md
```

## Quick Start

### 1. Create virtual environment & install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install PyTorch with CUDA (for NVIDIA GPUs) + remaining dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

*(For CPU-only machines, simply run `pip install -r requirements.txt`.)*

### 2. Run the Streamlit Demo

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

The first run automatically downloads the selected pretrained weights from Hugging Face Hub and caches them locally.

## Demo Features

- **Upload or Sample Selection:** Test on real PatchCamelyon (PCam) test patches (96×96 px) or multi-patch H&E tissue regions (576×576 px) with glass-slide background.
- **Model Selector:** Switch between `ResNet-50`, `ResNet-34`, and `ResNet-18` (TIA Toolbox PCam checkpoints).
- **Pipeline Visualization:** Inspect all 4 stages side-by-side: *Original Image → Tissue Mask → Probability Heatmap → Overlay*.
- **Interactive Controls:** Adjust the **probability threshold**, **sliding-window stride (overlap)**, and **heatmap opacity** live.
- **Region-Level Metrics & Top Suspects:** View peak metastasis probability, percentage of positive tissue area, patch counts, inference latency, and the top-3 highest-scoring patches.

## Presentation

The course presentation covering the JAMA 2017 CAMELYON16 study and this tech-demo is available in [`docs/Presentation_ACI.pptx`](docs/Presentation_ACI.pptx).
