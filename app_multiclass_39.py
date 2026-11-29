"""Streamlit web application for 39-class Plant Leaf Disease Classification."""

from __future__ import annotations

import base64
import io
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.model import load_model_and_class_names
from src.preprocessing import IMG_SIZE

MODEL_PATH = Path("models/multiclass_39_finetuned/leaf_disease_mobilenetv2_39_ft.keras")
CLASS_NAMES_PATH = Path("models/multiclass_39_finetuned/class_names.json")

# Locally maintained metadata for all 39 PlantVillage labels (educational summaries only).
LABEL_INFO: dict[str, dict[str, str]] = {
    "Apple___Apple_scab": {
        "crop": "Apple",
        "status": "Apple Scab",
        "description": "A fungal leaf and fruit disease caused by Venturia inaequalis, typically appearing as olive-green to dark brown lesions on leaves.",
    },
    "Apple___Black_rot": {
        "crop": "Apple",
        "status": "Black Rot",
        "description": "A fungal infection caused by Botryosphaeria obtusa that produces purple-flecked or frog-eye leaf spots.",
    },
    "Apple___Cedar_apple_rust": {
        "crop": "Apple",
        "status": "Cedar Apple Rust",
        "description": "A fungal disease caused by Gymnosporangium juniperi-virginianae, characterized by bright yellow-orange spots on apple foliage.",
    },
    "Apple___healthy": {
        "crop": "Apple",
        "status": "Healthy",
        "description": "Apple leaf showing normal green coloration without visible disease lesions or pest damage.",
    },
    "Background_without_leaves": {
        "crop": "Non-Leaf / Background",
        "status": "No Leaf Detected",
        "description": "Image category representing background surfaces or scenes without plant leaves.",
    },
    "Blueberry___healthy": {
        "crop": "Blueberry",
        "status": "Healthy",
        "description": "Blueberry leaf showing uniform healthy foliage without visible disease symptoms.",
    },
    "Cherry___Powdery_mildew": {
        "crop": "Cherry",
        "status": "Powdery Mildew",
        "description": "A fungal disease caused by Podosphaera clandestina, often visible as white powdery patches on leaf surfaces.",
    },
    "Cherry___healthy": {
        "crop": "Cherry",
        "status": "Healthy",
        "description": "Cherry leaf showing normal green tissue without visible fungal or bacterial symptoms.",
    },
    "Corn___Cercospora_leaf_spot Gray_leaf_spot": {
        "crop": "Corn (Maize)",
        "status": "Cercospora / Gray Leaf Spot",
        "description": "A fungal foliar disease caused by Cercospora zeae-maydis, forming rectangular gray-to-tan lesions bounded by leaf veins.",
    },
    "Corn___Common_rust": {
        "crop": "Corn (Maize)",
        "status": "Common Rust",
        "description": "A fungal disease caused by Puccinia sorghi, producing small cinnamon-brown pustules across corn leaves.",
    },
    "Corn___Northern_Leaf_Blight": {
        "crop": "Corn (Maize)",
        "status": "Northern Leaf Blight",
        "description": "A fungal disease caused by Exserohilum turcicum, characterized by long elliptical grayish-green or tan leaf lesions.",
    },
    "Corn___healthy": {
        "crop": "Corn (Maize)",
        "status": "Healthy",
        "description": "Corn leaf showing intact green tissue without rust pustules or necrotic blight lesions.",
    },
    "Grape___Black_rot": {
        "crop": "Grape",
        "status": "Black Rot",
        "description": "A fungal disease caused by Guignardia bidwellii, forming reddish-brown circular leaf spots with dark borders.",
    },
    "Grape___Esca_(Black_Measles)": {
        "crop": "Grape",
        "status": "Esca (Black Measles)",
        "description": "A grapevine trunk and foliar disease complex that produces tiger-stripe yellowing and necrotic bands between leaf veins.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "crop": "Grape",
        "status": "Leaf Blight (Isariopsis Leaf Spot)",
        "description": "A fungal leaf spot disease caused by Pseudocercospora vitis, appearing as irregular dark brown lesions on grape leaves.",
    },
    "Grape___healthy": {
        "crop": "Grape",
        "status": "Healthy",
        "description": "Grape leaf showing normal green coloration without visible fungal spots or interveinal discoloration.",
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "crop": "Orange (Citrus)",
        "status": "Huanglongbing (Citrus Greening)",
        "description": "A bacterial disease associated with Candidatus Liberibacter species, often causing blotchy asymmetric leaf mottling and yellowing.",
    },
    "Peach___Bacterial_spot": {
        "crop": "Peach",
        "status": "Bacterial Spot",
        "description": "A bacterial infection caused by Xanthomonas arboricola pv. pruni, creating small water-soaked or angular dark leaf spots.",
    },
    "Peach___healthy": {
        "crop": "Peach",
        "status": "Healthy",
        "description": "Peach leaf showing healthy green foliage without bacterial lesions or shot-hole symptoms.",
    },
    "Pepper,_bell___Bacterial_spot": {
        "crop": "Bell Pepper",
        "status": "Bacterial Spot",
        "description": "A bacterial disease caused by Xanthomonas species, producing water-soaked spots that turn dark brown or black on pepper leaves.",
    },
    "Pepper,_bell___healthy": {
        "crop": "Bell Pepper",
        "status": "Healthy",
        "description": "Bell pepper leaf showing smooth, uniform green tissue without visible spots or lesions.",
    },
    "Potato___Early_blight": {
        "crop": "Potato",
        "status": "Early Blight",
        "description": "A fungal disease caused by Alternaria solani, typically forming dark brown lesions with concentric target-like rings.",
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "status": "Late Blight",
        "description": "An oomycete disease caused by Phytophthora infestans, producing irregular water-soaked dark lesions on potato leaves.",
    },
    "Potato___healthy": {
        "crop": "Potato",
        "status": "Healthy",
        "description": "Potato leaf showing normal green appearance without blight lesions.",
    },
    "Raspberry___healthy": {
        "crop": "Raspberry",
        "status": "Healthy",
        "description": "Raspberry leaf showing normal green foliage without visible disease symptoms.",
    },
    "Soybean___healthy": {
        "crop": "Soybean",
        "status": "Healthy",
        "description": "Soybean leaf showing healthy green tissue without visible foliar lesions.",
    },
    "Squash___Powdery_mildew": {
        "crop": "Squash",
        "status": "Powdery Mildew",
        "description": "A fungal disease forming white, powdery circular patches on upper and lower squash leaf surfaces.",
    },
    "Strawberry___Leaf_scorch": {
        "crop": "Strawberry",
        "status": "Leaf Scorch",
        "description": "A fungal disease caused by Diplocarpon earlianum, producing small purplish-red spots that can coalesce on strawberry leaves.",
    },
    "Strawberry___healthy": {
        "crop": "Strawberry",
        "status": "Healthy",
        "description": "Strawberry leaf showing uniform green coloration without purple leaf-scorch spots.",
    },
    "Tomato___Bacterial_spot": {
        "crop": "Tomato",
        "status": "Bacterial Spot",
        "description": "A bacterial disease caused by Xanthomonas species, appearing as small dark, greasy-looking leaf spots.",
    },
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "status": "Early Blight",
        "description": "A fungal disease caused by Alternaria solani, forming brown-to-black lesions with concentric rings, often on older leaves.",
    },
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "status": "Late Blight",
        "description": "An oomycete disease caused by Phytophthora infestans, producing large dark water-soaked blotches on tomato foliage.",
    },
    "Tomato___Leaf_Mold": {
        "crop": "Tomato",
        "status": "Leaf Mold",
        "description": "A fungal disease caused by Passalora fulva, showing pale yellow upper-leaf spots with olive-green mold on the underside.",
    },
    "Tomato___Septoria_leaf_spot": {
        "crop": "Tomato",
        "status": "Septoria Leaf Spot",
        "description": "A fungal disease caused by Septoria lycopersici, creating numerous small circular spots with dark borders and light centers.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "crop": "Tomato",
        "status": "Two-Spotted Spider Mite Damage",
        "description": "Foliar feeding damage from Tetranychus urticae, often visible as fine yellow stippling and bronzing on tomato leaves.",
    },
    "Tomato___Target_Spot": {
        "crop": "Tomato",
        "status": "Target Spot",
        "description": "A fungal disease caused by Corynespora cassiicola, forming brown necrotic spots that often display concentric rings.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "crop": "Tomato",
        "status": "Tomato Yellow Leaf Curl Virus",
        "description": "A viral disease transmitted by whiteflies, characterized by upward leaf curling and yellowing of leaf margins.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "crop": "Tomato",
        "status": "Tomato Mosaic Virus",
        "description": "A viral infection causing mottled light- and dark-green mosaic patterns and occasional leaf distortion.",
    },
    "Tomato___healthy": {
        "crop": "Tomato",
        "status": "Healthy",
        "description": "Tomato leaf showing normal green coloration without visible spots, curling, or mottling.",
    },
}


def get_label_metadata(label: str) -> dict[str, str]:
    """Return structured crop, status, and description metadata for a dataset label."""
    if label in LABEL_INFO:
        return LABEL_INFO[label]
    if "___" in label:
        crop, status = label.split("___", 1)
        return {
            "crop": crop.replace("_", " "),
            "status": status.replace("_", " "),
            "description": "Dataset category from PlantVillage.",
        }
    return {
        "crop": "Unknown",
        "status": label.replace("_", " "),
        "description": "Dataset category from PlantVillage.",
    }


def group_labels_by_crop(class_names: list[str]) -> dict[str, list[dict[str, str]]]:
    """Group all supported class labels by crop name."""
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for label in class_names:
        meta = get_label_metadata(label)
        grouped[meta["crop"]].append({"label": label, **meta})
    return dict(sorted(grouped.items()))


def prepare_image_for_model(
    image_source,
    target_size: tuple[int, int] = IMG_SIZE,
) -> tuple[np.ndarray, Image.Image]:
    """Load, orient, convert to RGB, and resize to 224x224 float32 in [0, 255].

    The saved `mobilenetv2_leaf_cnn` model includes `mobilenet_v2.preprocess_input`
    internally, so input tensors must stay in [0, 255] to avoid double preprocessing.
    """
    with Image.open(image_source) as raw_img:
        rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")
        resized = rgb_img.resize(target_size, Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(arr, axis=0), rgb_img


def predict_leaf_disease(
    model: Any,
    class_names: list[str],
    image_source,
) -> dict[str, Any]:
    """Run deterministic inference on a single image without training augmentation."""
    batch, display_img = prepare_image_for_model(image_source, target_size=IMG_SIZE)
    raw_preds = model.predict(batch, verbose=0)
    if raw_preds.shape != (1, len(class_names)):
        raise ValueError(
            f"Unexpected prediction shape {raw_preds.shape}; "
            f"expected (1, {len(class_names)})."
        )

    probs = raw_preds[0]
    top_indices = np.argsort(probs)[::-1]
    top_idx = int(top_indices[0])
    top_label = class_names[top_idx]
    top_meta = get_label_metadata(top_label)

    top_3 = [
        {
            "label": class_names[int(idx)],
            "confidence": float(probs[int(idx)]),
            **get_label_metadata(class_names[int(idx)]),
        }
        for idx in top_indices[:3]
    ]

    return {
        "predicted_label": top_label,
        "crop": top_meta["crop"],
        "status": top_meta["status"],
        "description": top_meta["description"],
        "confidence": float(probs[top_idx]),
        "top_3": top_3,
        "output_shape": tuple(raw_preds.shape),
        "input_shape": tuple(batch.shape),
        "display_image": display_img,
    }


@st.cache_resource
def load_39_class_model():
    """Load and cache the 39-class MobileNetV2 model and class names."""
    if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
        return None, None, "39-class model or class_names.json not found in `models/multiclass_39_finetuned/`."
    try:
        model, class_names = load_model_and_class_names(MODEL_PATH, CLASS_NAMES_PATH)
        return model, class_names, None
    except Exception as exc:
        return None, None, f"Failed to load 39-class model: {exc}"


def _encode_preview_data_uri(image: Image.Image) -> str:
    """Encode a PIL RGB image as an inline PNG data URI for reliable Streamlit preview."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def main() -> None:
    st.set_page_config(
        page_title="Plant Leaf Disease Classification",
        page_icon="🌿",
        layout="wide",
    )

    st.title("Plant Leaf Disease Classification")
    st.write(
        "Multi-crop leaf disease classifier powered by **MobileNetV2** transfer learning, "
        "supporting **39 PlantVillage categories** across 14 plant species and background imagery."
    )

    model, class_names, load_error = load_39_class_model()
    if load_error:
        st.error(load_error)
        return

    col_upload, col_result = st.columns([1, 1.15], gap="large")

    with col_upload:
        st.subheader("1. Upload Leaf Image")
        uploaded_file = st.file_uploader(
            "Choose a leaf image (JPG, JPEG, or PNG)",
            type=["jpg", "jpeg", "png"],
        )

    if uploaded_file is not None:
        try:
            image_bytes = uploaded_file.getvalue()
            result = predict_leaf_disease(model, class_names, io.BytesIO(image_bytes))
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            with col_result:
                st.error(f"Could not process the uploaded image: {exc}")
            return
        except Exception as exc:
            with col_result:
                st.error(f"Prediction failed: {exc}")
            return

        with col_upload:
            preview_uri = _encode_preview_data_uri(result["display_image"])
            st.image(preview_uri, caption="Uploaded Image Preview", width="stretch")

        with col_result:
            st.subheader("2. Prediction Result")
            m1, m2 = st.columns(2)
            m1.metric("Predicted Crop", result["crop"])
            m2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")

            if result["status"] == "Healthy":
                st.success(f"**Status:** {result['status']}")
            else:
                st.warning(f"**Condition:** {result['status']}")

            st.caption(f"Dataset label: `{result['predicted_label']}`")

            st.markdown("**Top 3 Predictions**")
            for item in result["top_3"]:
                st.progress(
                    item["confidence"],
                    text=f"{item['crop']} — {item['status']} ({item['confidence'] * 100:.2f}%)",
                )

            with st.expander("About Predicted Category", expanded=True):
                st.write(f"**Crop:** {result['crop']}")
                st.write(f"**Condition / Status:** {result['status']}")
                st.write(result["description"])
                st.info(
                    "Note: Model predictions are educational estimates generated from PlantVillage "
                    "imagery and are not a substitute for professional agricultural or plant-pathology diagnosis."
                )
    else:
        with col_result:
            st.info("Upload a JPG, JPEG, or PNG leaf image on the left to run classification.")

    st.divider()

    with st.expander("Supported Categories (39 Classes Grouped by Crop)", expanded=False):
        grouped = group_labels_by_crop(class_names)
        cols = st.columns(3)
        for idx, (crop_name, items) in enumerate(grouped.items()):
            with cols[idx % 3]:
                st.markdown(f"**{crop_name}** ({len(items)})")
                for entry in items:
                    st.markdown(f"- {entry['status']} (`{entry['label']}`)")

    with st.expander("About the Model & Dataset", expanded=False):
        st.write(
            "- **Model Architecture:** Pretrained **MobileNetV2** (`224×224×3` RGB input, ImageNet weights, "
            "frozen backbone, `GlobalAveragePooling2D`, `Dropout(0.2)`, and `Dense(39, softmax)` head).\n"
            "- **Dataset:** PlantVillage (without augmentation), consisting of **55,448** images across **39** classes "
            "split into `38,797` training, `8,300` validation, and `8,351` test images.\n"
            "- **Evaluation:** Achieved **95.23%** accuracy across all `8,351` held-out test images (fine-tuned model)."
        )


if __name__ == "__main__":
    main()
