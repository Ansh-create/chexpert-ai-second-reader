"""
CV462 Final Project — Explainable AI Second Reader for
Multi-Label Chest X-ray Abnormality Detection

Streamlit presentation app.
Run locally:   streamlit run app.py
Run on Colab:  see RUN_ON_COLAB.md
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"

PRE_FIG = ASSETS / "preprocessing" / "figures"
PRE_REP = ASSETS / "preprocessing" / "reports"
BASE_FIG = ASSETS / "baseline" / "figures"
BASE_REP = ASSETS / "baseline" / "reports"
IMP_FIG = ASSETS / "improved" / "figures"
IMP_REP = ASSETS / "improved" / "reports"
CKPT_PATH = ASSETS / "improved" / "checkpoints" / "efficientnet_b0_improved_best.pt"
EXP_FIG = ASSETS / "explainability" / "figures"
EXP_REP = ASSETS / "explainability" / "reports"

FINDINGS = ["Cardiomegaly", "Edema", "Consolidation", "Atelectasis", "Pleural Effusion"]

# ---------------------------------------------------------------------------
# Page config + light styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Second Reader — CheXpert",
    page_icon="🫁",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b1220; }
    h1, h2, h3 { color: #e8edf7; }
    p, li, span, label, .stMarkdown { color: #c3cbdb; }
    .metric-card {
        background: #131c2e;
        border: 1px solid #22304a;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card .big { font-size: 1.8rem; font-weight: 700; color: #6fd3c7; }
    .metric-card .small { font-size: 0.85rem; color: #8b97b0; }
    .badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; margin-right: 6px;
    }
    .badge-green { background: #143d33; color: #6fd3c7; }
    .badge-amber { background: #3d3314; color: #e0c46f; }
    .badge-red   { background: #3d1c1c; color: #e08a8a; }
    .disclaimer {
        border-left: 3px solid #e0c46f; background: #1a1a12; padding: 0.8rem 1rem;
        border-radius: 4px; font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def metric_card(label, value, sub=""):
    st.markdown(
        f"""<div class="metric-card"><div class="big">{value}</div>
        <div class="small">{label}</div>
        <div class="small">{sub}</div></div>""",
        unsafe_allow_html=True,
    )


@st.cache_data
def load_json(path):
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("🫁 AI Second Reader")
st.sidebar.caption("CV462 Final Project · Group 1")
page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "1 · Preprocessing",
        "2 · Baseline Models",
        "3 · Improved Model",
        "4 · Explainability Gallery",
        "Live Demo",
        "Limitations",
    ],
)

st.sidebar.divider()
st.sidebar.markdown(
    """
    **Team**
    - Deblina Roy 
    - Ansh Gupta
    - Rahul Mishra
    - Nayan Dowerah
    """
)

# ---------------------------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------------------------
if page == "Overview":
    st.title("Explainable AI Second Reader")
    st.subheader("Multi-Label Chest X-ray Abnormality Detection · CheXpert")

    st.markdown(
        """
        This project explores whether a deep-learning model can act as an
        **AI second reader** for chest X-rays — detecting multiple findings,
        producing class-specific probabilities, explaining its decisions with
        Grad-CAM, and flagging disagreements with an initial read for
        further review. It is a research prototype, **not** a diagnostic device.
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Target findings", "5")
    with c2:
        metric_card("Test-set images", "32,409", "27,603 frontal")
    with c3:
        metric_card("Final macro AUROC", "0.799", "EfficientNet-B0")
    with c4:
        metric_card("Architectures compared", "3", "DenseNet121 / ResNet50 / EffNet-B0")

    st.markdown("#### Target findings")
    st.write(", ".join(FINDINGS))

    st.markdown("#### End-to-end workflow")
    st.markdown(
        """
```text
CheXpert Dataset
      ↓
Label Selection & Uncertainty Handling
      ↓
Patient-Level Train / Val / Test Splits
      ↓
Image Preprocessing (224×224, ImageNet norm)
      ↓
Baseline Models — DenseNet121 / ResNet50
      ↓
Improved Model — EfficientNet-B0 (focal loss, TTA, tuned thresholds)
      ↓
Grad-CAM Explainability
      ↓
Second-Reader Agreement / Disagreement Logic → Review Recommendation
```
        """
    )

    st.info(
        "Use the sidebar to walk through each stage, or jump straight to "
        "**Live Demo** to upload a chest X-ray and see the model, "
        "Grad-CAM, and second-reader logic run end-to-end."
    )

# ---------------------------------------------------------------------------
# STAGE 1 — PREPROCESSING
# ---------------------------------------------------------------------------
elif page == "1 · Preprocessing":
    st.title("Stage 1 — Preprocessing & Dataset Preparation")

    stats = load_json(PRE_REP / "preprocessing_statistics.json")
    d = stats["dataset_info"]
    p = stats["preprocessing"]

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Train records", f"{d['train_samples']:,}")
    with c2:
        metric_card("Validation records", f"{d['val_samples']:,}")
    with c3:
        metric_card("Test records", f"{d['test_samples']:,}")

    st.markdown(
        f"""
        Patient-level splits prevent leakage across partitions. Images are
        resized to **{p['image_size']}×{p['image_size']}**, converted from
        grayscale to RGB, and normalized with ImageNet statistics
        (mean `{p['normalization_mean']}`, std `{p['normalization_std']}`).
        """
    )

    st.markdown("#### Uncertainty handling & class weights")
    weights = stats["class_weights"]
    wdf = pd.DataFrame({"Finding": list(weights.keys()), "Positive-class weight": list(weights.values())})
    st.dataframe(wdf, hide_index=True, use_container_width=True)

    st.markdown("#### Dataset exploration figures")
    figs = sorted(PRE_FIG.glob("*.png"))
    labels = [f.stem.replace("_", " ").title() for f in figs]
    cols = st.columns(3)
    for i, (fig, label) in enumerate(zip(figs, labels)):
        with cols[i % 3]:
            st.image(str(fig), caption=label, use_container_width=True)

# ---------------------------------------------------------------------------
# STAGE 2 — BASELINE
# ---------------------------------------------------------------------------
elif page == "2 · Baseline Models":
    st.title("Stage 2 — Baseline Model Development")
    st.caption("DenseNet121 and ResNet50, ImageNet-pretrained, weighted BCE loss.")

    comp = load_csv(BASE_REP / "baseline_model_comparison.csv")
    st.markdown("#### Aggregate comparison")
    st.dataframe(comp, hide_index=True, use_container_width=True)

    st.markdown("#### Per-class metrics")
    per_class = load_csv(BASE_REP / "baseline_per_class_metrics_all_models.csv")
    model_choice = st.selectbox("Model", per_class["Model"].unique())
    st.dataframe(
        per_class[per_class["Model"] == model_choice].reset_index(drop=True),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("#### Figures")
    figs = ["model_comparison.png", "learning_curves_comparison.png",
            "roc_curves_comparison.png", "densenet121_confusion_matrices.png",
            "resnet50_confusion_matrices.png"]
    cols = st.columns(2)
    for i, f in enumerate(figs):
        p = BASE_FIG / f
        if p.exists():
            with cols[i % 2]:
                st.image(str(p), caption=f.replace(".png", "").replace("_", " ").title(),
                          use_container_width=True)

# ---------------------------------------------------------------------------
# STAGE 3 — IMPROVED MODEL
# ---------------------------------------------------------------------------
elif page == "3 · Improved Model":
    st.title("Stage 3 — Improved Model: EfficientNet-B0")

    summary = load_json(IMP_REP / "improved_summary_metrics.json")
    fixed = summary["metrics_fixed_threshold"]
    tuned = summary["metrics_tuned_threshold"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Macro AUROC", f"{summary['metrics_fixed_threshold']['macro_auroc']:.3f}")
    with c2:
        metric_card("Macro AP", f"{summary['metrics_fixed_threshold']['macro_ap']:.3f}")
    with c3:
        metric_card("Params", f"{summary['n_params']:,}")
    with c4:
        metric_card("Inference", f"{summary['inference_ms_per_image']:.1f} ms/img")

    st.markdown("#### Fixed vs. tuned decision threshold")
    thr_df = pd.DataFrame(
        {
            "Metric": ["Macro F1", "Micro F1", "Macro Precision", "Macro Recall",
                       "Subset Accuracy", "Hamming Loss"],
            "Fixed 0.50": [fixed["macro_f1"], fixed["micro_f1"], fixed["macro_precision"],
                           fixed["macro_recall"], fixed["subset_accuracy"], fixed["hamming_loss"]],
            "Tuned per-class": [tuned["macro_f1"], tuned["micro_f1"], tuned["macro_precision"],
                                tuned["macro_recall"], tuned["subset_accuracy"], tuned["hamming_loss"]],
        }
    )
    st.dataframe(thr_df, hide_index=True, use_container_width=True)
    st.markdown(
        "> Tuning thresholds per class raises F1 / precision / subset accuracy and "
        "lowers Hamming loss, but **macro recall drops from 0.7505 to 0.6421** — "
        "an important trade-off for a second-reader use case, where missing a "
        "positive finding may matter more than an extra false alarm."
    )

    st.markdown("#### Improved vs. baseline, per finding")
    cmp = load_csv(IMP_REP / "per_class_improved_vs_baseline.csv")
    st.dataframe(cmp, hide_index=True, use_container_width=True)

    st.markdown("#### Figures")
    figs = ["improved_vs_baseline.png", "improved_learning_curves.png",
            "improved_roc_curves.png", "improved_confusion_matrices.png"]
    cols = st.columns(2)
    for i, f in enumerate(figs):
        p = IMP_FIG / f
        if p.exists():
            with cols[i % 2]:
                st.image(str(p), caption=f.replace(".png", "").replace("_", " ").title(),
                          use_container_width=True)

# ---------------------------------------------------------------------------
# STAGE 4 — EXPLAINABILITY GALLERY (precomputed)
# ---------------------------------------------------------------------------
elif page == "4 · Explainability Gallery":
    st.title("Stage 4 — Explainability & Second-Reader Workflow")

    st.markdown(
        "Grad-CAM heatmaps from the notebook run, showing class-specific "
        "activations across true positives, false positives/negatives, and "
        "multi-label cases."
    )

    gallery = {
        "gradcam_pleural_effusion_true_positive.png": "Pleural Effusion — True Positive",
        "gradcam_cardiomegaly_true_positive.png": "Cardiomegaly — True Positive",
        "gradcam_consolidation_false_negative.png": "Consolidation — False Negative",
        "gradcam_edema_false_positive.png": "Edema — False Positive",
        "gradcam_multilabel_comparison.png": "Multi-label case — Cardiomegaly vs. Atelectasis",
        "gradcam_cardiomegaly_threshold_disagreement.png": "Cardiomegaly — Threshold Disagreement",
        "representative_model_prediction_cases.png": "Representative prediction cases",
        "fixed_vs_tuned_threshold_performance.png": "Fixed vs. tuned threshold performance",
        "second_reader_decisions.png": "Second-reader decision breakdown",
    }
    cols = st.columns(2)
    for i, (fname, caption) in enumerate(gallery.items()):
        p = EXP_FIG / fname
        if p.exists():
            with cols[i % 2]:
                st.image(str(p), caption=caption, use_container_width=True)

    st.markdown("#### Second-reader outcomes (sample cases)")
    sr = load_csv(EXP_REP / "second_reader_results.csv")
    st.dataframe(sr, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# LIVE DEMO
# ---------------------------------------------------------------------------
elif page == "Live Demo":
    st.title("Live Demo — Upload a Chest X-ray")
    st.markdown(
        "Runs the trained **EfficientNet-B0** checkpoint end-to-end: "
        "prediction probabilities → fixed/tuned threshold decisions → "
        "Grad-CAM → simulated second-reader flag."
    )
    st.markdown(
        '<div class="disclaimer">⚠️ Research prototype only. Not a medical '
        'device. Do not use for real clinical decisions.</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    if not CKPT_PATH.exists():
        st.error(f"Checkpoint not found at {CKPT_PATH}. Live demo unavailable.")
    else:
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            from torchvision import models, transforms
        except ImportError:
            st.error(
                "PyTorch / torchvision are not installed in this environment. "
                "Install with `pip install torch torchvision` and rerun."
            )
            st.stop()

        @st.cache_resource
        def load_model():
            device = "cuda" if torch.cuda.is_available() else "cpu"
            try:
                checkpoint = torch.load(CKPT_PATH, map_location=device, weights_only=False)
            except TypeError:
                # Older torch versions don't have the weights_only kwarg.
                checkpoint = torch.load(CKPT_PATH, map_location=device)
            model = models.efficientnet_b0(weights=None)
            num_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_features, len(FINDINGS))
            model.load_state_dict(checkpoint["model_state_dict"])
            model = model.to(device)
            model.eval()
            return model, device

        class GradCAM:
            def __init__(self, model, target_layer):
                self.model = model
                self.target_layer = target_layer
                self.activations = None
                self.gradients = None
                self.target_layer.register_forward_hook(self._forward_hook)

            def _forward_hook(self, module, inputs, output):
                self.activations = output
                output.register_hook(self._save_gradients)

            def _save_gradients(self, gradients):
                self.gradients = gradients

            def generate(self, input_tensor, class_index, image_size):
                self.model.eval()
                self.model.zero_grad()
                logits = self.model(input_tensor)
                probabilities = torch.sigmoid(logits).detach().cpu().numpy()[0]
                target_score = logits[0, class_index]
                target_score.backward()
                activations = self.activations.detach()
                gradients = self.gradients.detach()
                weights = gradients.mean(dim=(2, 3), keepdim=True)
                cam = (weights * activations).sum(dim=1, keepdim=True)
                cam = torch.relu(cam)
                cam = F.interpolate(cam, size=(image_size, image_size),
                                     mode="bilinear", align_corners=False)
                cam = cam.squeeze().cpu().numpy()
                cmin, cmax = cam.min(), cam.max()
                cam = (cam - cmin) / (cmax - cmin) if cmax > cmin else np.zeros_like(cam)
                return cam, probabilities

        IMAGE_SIZE = 224
        IMG_MEAN = [0.485, 0.456, 0.406]
        IMG_STD = [0.229, 0.224, 0.225]
        thresholds = load_json(IMP_REP / "tuned_thresholds.json")

        test_transform = transforms.Compose(
            [
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
            ]
        )

        with st.spinner("Loading model checkpoint..."):
            model, device = load_model()
            gradcam = GradCAM(model, model.features[-1])

        uploaded = st.file_uploader(
            "Upload a frontal chest X-ray (JPG/PNG)", type=["jpg", "jpeg", "png"]
        )

        c1, c2 = st.columns(2)
        with c1:
            initial_reader = st.radio(
                "Simulated initial-reader assessment (optional, for second-reader demo)",
                ["Not provided", "Positive", "Negative"],
                horizontal=True,
            )
        with c2:
            target_finding_for_gradcam = st.selectbox("Grad-CAM target finding", FINDINGS)

        if uploaded is not None:
            image = Image.open(uploaded).convert("RGB")
            input_tensor = test_transform(image).unsqueeze(0).to(device)

            class_index = FINDINGS.index(target_finding_for_gradcam)
            heatmap, probabilities = gradcam.generate(input_tensor, class_index, IMAGE_SIZE)

            col_img, col_cam = st.columns(2)
            with col_img:
                st.image(image, caption="Uploaded X-ray", use_container_width=True)
            with col_cam:
                import matplotlib.cm as cm

                base = np.array(image.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(float) / 255.0
                heat_rgb = cm.jet(heatmap)[:, :, :3]
                overlay = 0.55 * base + 0.45 * heat_rgb
                overlay = np.clip(overlay, 0, 1)
                st.image(overlay, caption=f"Grad-CAM — {target_finding_for_gradcam}",
                          use_container_width=True)

            st.markdown("#### Predictions")
            rows = []
            for finding, prob in zip(FINDINGS, probabilities):
                fixed_pred = int(prob >= 0.5)
                tuned_thr = thresholds["tuned_thresholds"][finding]
                tuned_pred = int(prob >= tuned_thr)
                rows.append(
                    {
                        "Finding": finding,
                        "Probability": round(float(prob), 4),
                        "Fixed (0.50) decision": "Positive" if fixed_pred else "Negative",
                        "Tuned threshold": tuned_thr,
                        "Tuned decision": "Positive" if tuned_pred else "Negative",
                    }
                )
            pred_df = pd.DataFrame(rows)
            st.dataframe(pred_df, hide_index=True, use_container_width=True)

            st.markdown("#### Simulated second-reader outcome")
            ai_positive = pred_df.loc[
                pred_df["Finding"] == target_finding_for_gradcam, "Tuned decision"
            ].iloc[0] == "Positive"

            if initial_reader == "Not provided":
                st.markdown(
                    '<span class="badge badge-amber">AI-only output</span> '
                    "Provide a simulated initial-reader call to see the "
                    "agreement / disagreement logic.",
                    unsafe_allow_html=True,
                )
            else:
                reader_positive = initial_reader == "Positive"
                if reader_positive == ai_positive:
                    outcome = f"Agreement — {'Positive' if ai_positive else 'Negative'}"
                    badge = "badge-green"
                else:
                    outcome = f"Review Recommended — AI {'Positive' if ai_positive else 'Negative'}"
                    badge = "badge-red"
                st.markdown(
                    f'<span class="badge {badge}">{outcome}</span> for '
                    f"**{target_finding_for_gradcam}**",
                    unsafe_allow_html=True,
                )
        else:
            st.info("Upload a frontal chest X-ray to run the model.")

# ---------------------------------------------------------------------------
# LIMITATIONS
# ---------------------------------------------------------------------------
elif page == "Limitations":
    st.title("Limitations & Research-Use Disclaimer")
    st.markdown(
        """
        - The project is **not clinically validated**.
        - CheXpert labels come from clinical reports, not prospective specialist annotation.
        - Initial-reader assessments in the second-reader workflow are **simulated** using dataset labels.
        - Grad-CAM provides qualitative saliency only — it is not lesion segmentation.
        - Model probabilities and heatmaps are **not definitive diagnoses**.
        - Threshold optimization targeted model performance (F1), not clinical operating requirements.
        - Only five findings are modeled, on **frontal** chest X-rays only.
        - No external dataset validation was performed.
        - Real-world deployment would require calibration, fairness analysis, external
          validation, prospective clinical studies, and integration with clinical workflows.
        """
    )
    st.markdown(
        '<div class="disclaimer">This project is intended solely for academic and '
        "research purposes. The models, predictions, Grad-CAM visualizations, "
        "thresholds, and second-reader workflow are not medical devices and must "
        "not be used as substitutes for diagnosis or interpretation by qualified "
        "healthcare professionals.</div>",
        unsafe_allow_html=True,
    )
