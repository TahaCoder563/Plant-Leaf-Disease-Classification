"""Streamlit web application for Plant Leaf Disease Classification."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from src.model import load_model_and_class_names
from src.preprocessing import IMG_SIZE

MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "leaf_disease_mobilenetv2.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"


def prepare_image_for_model(
    image_source,
    target_size: tuple[int, int] = IMG_SIZE,
) -> np.ndarray:
    """Resize image to 224x224 RGB float32 in [0, 255] matching training/evaluation.

    The saved `mobilenetv2_leaf_cnn` model includes `mobilenet_v2.preprocess_input`
    internally, so input tensors must remain in [0, 255] to avoid double scaling.
    """
    with Image.open(image_source) as img:
        rgb_img = img.convert("RGB")
        resized = rgb_img.resize(target_size, Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def predict_leaf_disease(
    model: Any,
    class_names: list[str],
    image_source,
) -> dict[str, Any]:
    """Run inference on a single leaf image without training augmentation."""
    batch = prepare_image_for_model(image_source, target_size=IMG_SIZE)
    probs = model.predict(batch, verbose=0)[0]
    top_idx = int(np.argmax(probs))
    return {
        "predicted_class": class_names[top_idx],
        "confidence": float(probs[top_idx]),
        "probabilities": {
            name: float(prob) for name, prob in zip(class_names, probs)
        },
        "input_shape": tuple(batch.shape),
    }


@st.cache_resource
def load_trained_model():
    """Load TensorFlow, the saved MobileNetV2 model, and ordered class names."""
    if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
        return None, None, "Model or class_names.json not found in `models/`."
    try:
        model, class_names = load_model_and_class_names(MODEL_PATH, CLASS_NAMES_PATH)
        return model, class_names, None
    except Exception as exc:
        return None, None, f"Failed to load model: {exc}"


def main() -> None:
    st.set_page_config(
        page_title="Plant Leaf Disease Classification",
        page_icon="🌿",
        layout="centered",
    )

    st.title("Plant Leaf Disease Classification")
    st.write(
        "Upload a tomato plant leaf image to classify it using the trained "
        "MobileNetV2 transfer-learning model."
    )

    model, class_names, load_error = load_trained_model()
    if load_error:
        st.error(load_error)
        return

    uploaded_file = st.file_uploader(
        "Choose a plant leaf image", type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")

        preview_buf = io.BytesIO()
        image.save(preview_buf, format="PNG")
        preview_b64 = base64.b64encode(preview_buf.getvalue()).decode("ascii")
        st.image(
            f"data:image/png;base64,{preview_b64}",
            caption="Uploaded Leaf Image",
            width="stretch",
        )

        result = predict_leaf_disease(model, class_names, io.BytesIO(image_bytes))

        st.subheader(f"Prediction: {result['predicted_class']}")
        st.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
        st.caption(f"Model input shape: `{result['input_shape']}` (224x224 RGB)")

        st.write("Class Probabilities:")
        for name, prob in sorted(
            result["probabilities"].items(), key=lambda item: item[1], reverse=True
        ):
            st.progress(float(prob), text=f"{name}: {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
