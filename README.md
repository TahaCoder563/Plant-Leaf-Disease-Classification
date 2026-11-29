# Plant Leaf Disease Classification

## Project Objective

Classify plant leaf images into approximately 3–5 healthy and diseased categories using **Transfer Learning** with a pretrained **MobileNetV2** convolutional neural network.

## Technologies Used

- **Python 3.12** — Core programming language
- **UV** — Dependency and virtual environment management (`pyproject.toml` and `uv.lock`)
- **TensorFlow / Keras** — Deep learning framework and pretrained **MobileNetV2** backbone
- **Jupyter Notebook** — Interactive experimentation, EDA, and model training
- **Streamlit** — Interactive web application for leaf image upload and prediction
- **NumPy & Pandas** — Numerical computing and data handling
- **Matplotlib & Seaborn** — Data and training/evaluation visualization
- **Scikit-learn** — Additional ML utilities
- **Pillow (PIL)** — Image loading, validation, resizing, and augmentation

## Project Structure

```text
Plant-Leaf-Disease-Classification/
├── dataset/                                     # Plant leaf image dataset (3–5 classes)
├── models/                                      # Saved trained model (.keras) & class_names.json
├── notebooks/
│   └── plant_leaf_disease_classification.ipynb  # EDA, preprocessing, MobileNetV2 training & evaluation
├── src/
│   ├── __init__.py
│   ├── dataset_utils.py                         # Dataset inspection & train/val/test splitting
│   ├── preprocessing.py                         # Resizing (224x224), [-1, 1] scaling & augmentation
│   ├── model.py                                 # MobileNetV2 transfer learning builder
│   └── evaluate.py                              # Accuracy, Precision, Recall, F1 & Confusion Matrix
├── app.py                                       # Streamlit web application
├── pyproject.toml                               # Project configuration and dependencies
├── uv.lock                                      # Locked dependency versions
├── README.md                                    # Project documentation
└── .gitignore                                   # Git ignore rules
```

## Setup & Execution (UV)

All dependencies are already declared in `pyproject.toml` and locked in `uv.lock`.

### 1. Inspect & Organize the Dataset

Place your 3–5 class folders inside `dataset/` (for example `dataset/healthy/`, `dataset/early_blight/`, `dataset/late_blight/`), then inspect:

```powershell
uv run --no-sync python -m src.dataset_utils --dataset-dir dataset
```

To split a flat class-folder dataset into `train/` (70%), `val/` (15%), and `test/` (15%):

```powershell
uv run --no-sync python -m src.dataset_utils --dataset-dir dataset_raw --split-output dataset
```

### 2. Run the Jupyter Notebook

```powershell
uv run --no-sync jupyter notebook notebooks/plant_leaf_disease_classification.ipynb
```

### 3. Launch the Streamlit Application

```powershell
uv run --no-sync streamlit run app.py
```

## Current Windows Environment Note

- **Working on this Windows machine:** `numpy`, `matplotlib`, `pillow`, `notebook`, and `streamlit` load and run cleanly, along with `src/dataset_utils.py`, `src/preprocessing.py` (PIL/NumPy helpers), `src/evaluate.py`, and `app.py`.
- **Blocked by Windows Smart App Control (Event ID 3077 / Error 4551):** `tensorflow` (e.g., `_pywrap_server_lib.pyd`, `_ml_dtypes_ext.cp312-win_amd64.pyd`), `pandas`, `scikit-learn`, and `seaborn` are currently blocked at runtime because Windows 11 Smart App Control is in Enforcement Mode and blocks unsigned `.pyd` extensions without cloud reputation. Training and TensorFlow inference in the notebook and `app.py` require an environment where TensorFlow's `.pyd` extensions are permitted to load.
