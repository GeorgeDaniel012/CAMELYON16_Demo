"""
CAMELYON16 Tech-Demo — Streamlit Web Application.

Interactive demonstration of deep-learning-based lymph node metastasis
detection in breast cancer H&E histopathology images (Bejnordi et al., JAMA 2017).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from matplotlib import pyplot as plt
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


def plot_prob_histogram(patch_probs: list[float], threshold: float):
    fig, ax = plt.subplots(figsize=(5.5, 2.6), dpi=120)
    ax.hist(patch_probs, bins=20, range=(0, 1), color="#3b82f6", alpha=0.82, edgecolor="white")
    ax.axvline(threshold, color="#ef4444", linestyle="--", linewidth=1.8, label=f"Threshold ({threshold:.2f})")
    ax.set_xlabel("Patch Metastasis Probability")
    ax.set_ylabel("Patch Count")
    ax.set_title("Patch-Level Probability Distribution", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def main():
    st.title("🔬 CAMELYON16 Tech-Demo: Lymph Node Metastasis Detection")
    st.caption(
        "Deep learning pipeline inspired by **Bejnordi et al. (JAMA, 2017)** — "
        "*Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer* "
        "([PubMed 29234806](https://pubmed.ncbi.nlm.nih.gov/29234806/))."
    )

    # Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Configuration")

        model_key = st.selectbox(
            "Pretrained CNN Model (PCam)",
            options=list(AVAILABLE_MODELS.keys()),
            index=0,
            help="TIA Toolbox CNNs pretrained on PatchCamelyon (96×96 patches derived from CAMELYON16).",
        )

        st.divider()
        st.subheader("Pipeline Parameters")
        threshold = st.slider(
            "Decision Threshold",
            min_value=0.10,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help="Minimum probability required to classify a patch/region as suspicious for metastasis.",
        )
        stride = st.select_slider(
            "Sliding-Window Stride (px)",
            options=[24, 32, 48, 96],
            value=48,
            help="Smaller stride = denser overlap and smoother heatmap (slightly slower).",
        )
        use_tissue_mask = st.checkbox(
            "Enable Tissue Mask (Filter White Background)",
            value=True,
            help="Step 1 of CAMELYON16 pipeline: skip empty glass-slide background before CNN inference.",
        )
        heatmap_alpha = st.slider(
            "Heatmap Overlay Opacity",
            min_value=0.15,
            max_value=0.85,
            value=0.50,
            step=0.05,
        )

        st.divider()
        device_str = get_device().upper()
        st.markdown(f"**Compute Device:** `{device_str}`")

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
            stride=stride,
            threshold=threshold,
            heatmap_alpha=heatmap_alpha,
            use_tissue_mask=use_tissue_mask,
        )

    # Verdict Banner & Metrics
    st.subheader("2. Diagnostic Summary (Slide / Region Level)")
    if result.is_positive:
        st.error(
            f"**Verdict: {result.verdict}** — Peak metastasis probability **{result.max_prob * 100:.1f}%** "
            f"(threshold: {threshold * 100:.0f}%)",
            icon="🚨",
        )
    else:
        st.success(
            f"**Verdict: {result.verdict}** — Peak metastasis probability **{result.max_prob * 100:.1f}%** "
            f"(threshold: {threshold * 100:.0f}%)",
            icon="✅",
        )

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
    st.caption(f"Input: **{image_label}** ({selected_image.width}×{selected_image.height} px) | Mode: `{result.mode}`")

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

    # Detailed Breakdown: Top Suspicious Patches + Histogram
    if result.mode == "sliding_window":
        st.subheader("4. Patch-Level Evidence & Distribution")
        d1, d2 = st.columns([1.15, 1.0])

        with d1:
            st.markdown("**Top Suspicious Regions (96×96 px)**")
            if result.top_patches:
                pcols = st.columns(len(result.top_patches))
                for idx, (pcol, patch) in enumerate(zip(pcols, result.top_patches), start=1):
                    with pcol:
                        st.image(
                            patch.image,
                            caption=f"#{idx}: {patch.probability * 100:.1f}% @ ({patch.x}, {patch.y})",
                            width="stretch",
                        )
            else:
                st.write("No patches evaluated.")

        with d2:
            fig = plot_prob_histogram(result.patch_probs, threshold)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    # Educational Expander linking directly to the JAMA 2017 paper
    with st.expander("📄 How this maps to the JAMA 2017 CAMELYON16 Study"):
        st.markdown(
            """
            1. **Dataset (CAMELYON16 → PatchCamelyon):** The original JAMA 2017 study evaluated 32 deep learning algorithms on 129 Whole Slide Images (WSIs) of sentinel lymph nodes. **PatchCamelyon (PCam)** is the official benchmark of 327,680 H&E patches (96×96 px) extracted directly from CAMELYON16.
            2. **Stage 1 — Tissue Masking:** White glass-slide background is filtered using HSV saturation + luminance thresholding to focus compute strictly on lymph node tissue.
            3. **Stage 2 — Patch CNN Classification:** A ResNet trained on PCam (TIA Toolbox) evaluates overlapping 96×96 patches and outputs a metastasis probability $P(\\text{tumor} \\mid \\text{patch}) \\in [0, 1]$, assembled into a spatial probability heatmap.
            4. **Stage 3 — Region/Slide Aggregation:** Following the CAMELYON16 winning strategy (Wang et al. / DIDSR), patch probabilities are aggregated into slide-level indicators (peak probability, suspicious tissue area %, and patch distribution) to flag metastatic foci.
            """
        )


if __name__ == "__main__":
    main()
