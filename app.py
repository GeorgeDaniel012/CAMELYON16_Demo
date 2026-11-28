"""
CAMELYON16 Tech-Demo — Streamlit Web Application.

Interactive demonstration of deep-learning-based lymph node metastasis
detection in breast cancer H&E histopathology images (Bejnordi et al., JAMA 2017).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import streamlit as st
from PIL import Image

from inference import AVAILABLE_MODELS, get_device, load_model, run_inference

SAMPLES_DIR = Path(__file__).parent / "samples"

SAMPLE_DESCRIPTIONS: Dict[str, str] = {
    "real_metastasis_breast_carcinoma.jpg": "Real WSI Micrograph — Breast Carcinoma Metastasis in Lymph Node (960×768, Wikimedia CC BY-SA)",
    "real_metastasis_ductal_carcinoma.jpg": "Real WSI Micrograph — Metastatic Invasive Ductal Carcinoma (960×718, Wikimedia CC0)",
    "real_normal_lymph_node_1.jpg": "Real WSI Micrograph — Normal Lymph Node Histology (960×792, Wikimedia CC BY-SA)",
    "region_metastasis_cluster.png": "PCam Composite — Focal Metastasis Cluster (576×576 from PCam test patches)",
    "region_normal_lymph_node.png": "PCam Composite — Normal Lymph Node Tissue (576×576 from PCam test patches)",
    "pcam_metastasis_patch_1.png": "Single Patch — Metastasis #1 (96×96 real PCam test patch)",
    "pcam_metastasis_patch_2.png": "Single Patch — Metastasis #2 (96×96 real PCam test patch)",
    "pcam_normal_patch_1.png": "Single Patch — Normal #1 (96×96 real PCam test patch)",
    "pcam_normal_patch_2.png": "Single Patch — Normal #2 (96×96 real PCam test patch)",
}

st.set_page_config(
    page_title="CAMELYON16 Tech-Demo | Metastasis Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading pretrained PatchCamelyon model...")
def get_cached_model(model_key: str):
    return load_model(model_key)


def get_available_samples() -> Dict[str, Path]:
    if not SAMPLES_DIR.exists():
        return {}
    samples: Dict[str, Path] = {}
    for fname in SAMPLE_DESCRIPTIONS:
        p = SAMPLES_DIR / fname
        if p.exists():
            samples[SAMPLE_DESCRIPTIONS[fname]] = p
    # include any other image dropped in samples!!
    for p in sorted(SAMPLES_DIR.glob("*")):
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            if p.name not in SAMPLE_DESCRIPTIONS:
                samples[p.name] = p
    return samples


def main():
    st.title("🔬 CAMELYON16 Tech-Demo: Lymph Node Metastasis Detection")
    st.caption(
        "Deep learning pipeline inspired by **Bejnordi et al. (JAMA, 2017)** — "
        "*Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer* "
        "([PubMed 29234806](https://pubmed.ncbi.nlm.nih.gov/29234806/))."
    )

    st.subheader("0. Configuration")

    model_key = st.selectbox(
        "Pretrained CNN Model (PCam)",
        options=list(AVAILABLE_MODELS.keys()),
        index=0,
        help="TIA Toolbox CNNs pretrained on PatchCamelyon (96×96 patches derived from CAMELYON16).",
    )

    # Input Selection
    st.subheader("1. Select or Upload Histopathology Image (H&E)")
    col_in1, col_in2 = st.columns([1.2, 1.0])

    samples = get_available_samples()
    uploaded_file = None
    selected_image: Image.Image | None = None
    image_label = ""

    with col_in1:
        uploaded_file = st.file_uploader(
            "Upload a custom H&E patch or WSI crop (PNG / JPG / TIF)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
        )

    with col_in2:
        if samples:
            sample_choice = st.selectbox(
                "Or pick a built-in PatchCamelyon sample:",
                options=list(samples.keys()),
                index=0,
            )
        else:
            sample_choice = None
            st.warning("No sample images found in `samples/`.")

    if uploaded_file is not None:
        selected_image = Image.open(uploaded_file).convert("RGB")
        image_label = f"Uploaded: {uploaded_file.name}"
    elif sample_choice is not None:
        selected_image = Image.open(samples[sample_choice]).convert("RGB")
        image_label = sample_choice

    if selected_image is None:
        st.stop()

    # Load model and run inference
    model, transform, device = get_cached_model(model_key)

    with st.spinner("Running tissue segmentation, CNN patch inference & heatmap generation..."):
        result = run_inference(
            image=selected_image,
            model=model,
            transform=transform,
            device=device,
            patch_size=96,
            stride=48,
            threshold=0.6,
            heatmap_alpha=0.5,
            use_tissue_mask=True,
        )

    # Verdict Banner & Metrics
    st.subheader("2. Diagnostic Summary (Slide / Region Level)")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Peak Probability", f"{result.max_prob * 100:.1f}%")
    m2.metric("Mean Tissue Prob.", f"{result.mean_tissue_prob * 100:.1f}%")
    m3.metric("Suspicious Area", f"{result.positive_area_pct:.1f}%")
    m4.metric(
        "Patches Evaluated",
        f"{result.tissue_patches} / {result.total_patches}",
        help="Tissue patches analyzed out of total sliding-window positions.",
    )
    m5.metric("Inference Time", f"{result.inference_time_sec * 1000:.0f} ms")

    # 4-Stage Pipeline Visualization
    st.subheader("3. Pipeline Visualization (Original → Tissue Mask → Heatmap → Overlay)")
    st.caption(f"Input: **{image_label}** ({selected_image.width}×{selected_image.height} px)")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.image(selected_image, caption="1. Original H&E Image", width="stretch")
    with c2:
        st.image(result.tissue_mask_vis, caption="2. Tissue Segmentation Mask", width="stretch")
    with c3:
        st.image(result.heatmap_rgb, caption="3. Probability Heatmap (Turbo)", width="stretch")
    with c4:
        st.image(result.overlay_rgb, caption="4. Metastasis Overlay", width="stretch")

    # Colorbar legend
    st.caption(
        "Heatmap scale: 🟦 **0% (Normal)** → 🟩 **~40%** → 🟨 **~65%** → 🟥 **100% (High Metastasis Probability)**"
    )


if __name__ == "__main__":
    main()
