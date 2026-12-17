<div align="center">

# DeepFake Detector

**Multi-Model Deepfake & AI-Generated Media Detection Suite**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An interactive **deepfake and AI-generated image/video detection web application** built with **Streamlit**, combining pretrained **Vision Transformer (ViT)** detectors and a custom-trained **EfficientNetB0** face-swap classifier with **MTCNN face extraction**, **Grad-CAM visual explanations**, **ROC-AUC evaluation**, and **social-media compression robustness benchmarking**.

</div>

---

## Key Features

- **Multi-Engine Detection**
  - **Pretrained Ensemble (Recommended):** Combines `Smogy/SMOGY-Ai-images-detector` and `haywoodsloan/ai-image-detector-deploy` from Hugging Face for high accuracy across modern AI-generated and manipulated images.
  - **Pretrained Fast Mode:** Single-model ViT inference via `Smogy/SMOGY-Ai-images-detector`.
  - **Local Face-Swap CNN:** Custom-trained **EfficientNetB0** binary classifier (`128×128` RGB face crops) with sigmoid probability output (`tmp_checkpoint/best_model.keras`).
  - **AI-Generated Video Analysis (Optional):** Supports `CakeLens v5` for fully synthetic videos (Sora, Veo, Kling, Runway, Pika, etc.).
- **Images, Videos & Live Webcam**
  - Batch upload for images (`.jpg`, `.jpeg`, `.png`) and videos (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`), plus built-in webcam capture.
  - Video analysis supports configurable frame sampling and aggregation strategies (**Mean**, **Median**, and **Most-suspicious 20% of frames**).
- **Face Detection & Explainability**
  - Optional **MTCNN** face cropping (`30%` margin, `>= 95%` confidence) with single-largest or all-faces analysis.
  - **Grad-CAM Heatmaps** for the local EfficientNetB0 model highlighting facial regions driving the `FAKE` prediction.
- **Built-in Evaluation & Threshold Tuning**
  - Evaluate labeled `real/` and `fake/` test directories directly in the UI with **Accuracy, Precision, Recall, Specificity, F1, Confusion Matrix, ROC Curve, and ROC-AUC**.
  - Automatic optimal cutoff suggestion using **Youden's J statistic** and configurable **Uncertain Band** abstention.
- **Robustness Stress Testing**
  - Benchmark single images or entire test folders under **JPEG compression** (`q=90` to `q=10`), **Gaussian blur**, **Gaussian noise**, **downscaling**, and a **WhatsApp-like (`0.5× + JPEG 40`)** pipeline.
- **Exportable Reports**
  - Download summary, frame-by-frame detail, and robustness results as CSV files.

---

## Architecture & Pipeline

```text
Input (Image / Video / Webcam)
   ├──► Pretrained ViT Ensemble (Hugging Face Transformers) ──► REAL / FAKE Score
   └──► Optional MTCNN Face Crop (128×128, 30% margin)
           └──► Custom EfficientNetB0 CNN ──► REAL / FAKE Score + Grad-CAM Heatmap
```

---

## Project Structure

```text
├── webapp.py                               # Main Streamlit web application (4 interactive tabs)
├── main.py                                 # Entrypoint alias launching webapp.py
├── run_app.bat                             # Windows one-click launcher (auto-trains if missing)
├── requirements.txt                        # Python dependencies
├── packages.txt                            # System libraries for Linux / Streamlit Cloud
├── .streamlit/config.toml                  # Streamlit dark theme & upload configuration
├── tmp_checkpoint/
│   └── best_model.keras                    # Pre-trained local EfficientNetB0 weights
├── prepare_and_train.py                    # Downloads Sowaiba01/Deepfake & trains EfficientNetB0
├── train_kaggle.py                         # Balanced training pipeline from Kaggle Dataset.zip
├── evaluate.py                             # Standalone CLI evaluation for ViT detectors
├── batch_test.py                           # Batch inference utility
├── test_pretrained.py / test_tensorflow.py # Backend verification scripts
├── 00-convert_video_to_image.py            # Video frame extraction with resolution scaling
├── 01a-crop_faces_with_mtcnn.py            # Face cropping with MTCNN
├── 01b-crop_faces_with_azure-vision-api.py # Optional cloud face cropping via Azure Vision API
├── 02-prepare_fake_real_dataset.py         # Class balancing & train/val/test splitting
└── 03-train_cnn_*.py                       # CNN training variants (fixed, large dataset, transfer)
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd DeepFake-Detector
pip install -r requirements.txt
```

### 2. Launch the Web App

```bash
streamlit run webapp.py
```

Or on Windows, double-click **`run_app.bat`**.

> **Note:** On the first run of the Pretrained Ensemble mode, Hugging Face model weights are downloaded and cached automatically.

---

## Training the Local EfficientNetB0 Model (Optional)

A trained checkpoint is included at `tmp_checkpoint/best_model.keras`. To retrain from scratch on a balanced face-swap dataset (`Sowaiba01/Deepfake` from Hugging Face):

```bash
python prepare_and_train.py
# Or specify custom split counts:
python prepare_and_train.py --train-per-class 1500 --val-per-class 300 --test-per-class 300
```

To evaluate the pretrained ViT models from the command line on `split_dataset/test`:

```bash
python evaluate.py
```

---

## Cloud Deployment (Streamlit Community Cloud / Hugging Face Spaces)

1. Push this repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io/), create a new app pointing to `webapp.py` (or `main.py`).
3. `packages.txt` and `requirements.txt` automatically provision OpenCV, TensorFlow, PyTorch, Transformers, and MTCNN dependencies.

---

## Disclaimer

Automated detection scores are probabilistic indicators rather than definitive forensic proof. Frame-by-frame classifiers do not capture temporal motion artifacts across video frames and may degrade on unseen synthesis architectures or extreme compression.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
