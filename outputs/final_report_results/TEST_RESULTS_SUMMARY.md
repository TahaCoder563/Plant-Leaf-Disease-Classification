# Plant Leaf Disease Classification (39 Classes) — Test Results Summary

## 1. Overall Model Comparison (Held-Out Test Set: 8,351 Images)

Evaluated on `dataset/all_classes_split/test/` (`8,351` images across `39` PlantVillage classes) with identical `224×224` RGB MobileNetV2 preprocessing and class ordering.

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted Precision | Weighted Recall | Weighted F1-Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **39-class Baseline MobileNetV2** (`leaf_disease_mobilenetv2_39.keras`) | 0.9471 (94.71%) | 0.9386 | 0.9386 | 0.9367 | 0.9503 | 0.9471 | 0.9475 |
| **39-class Fine-Tuned MobileNetV2** (`leaf_disease_mobilenetv2_39_ft.keras`) | **0.9523 (95.23%)** | **0.9431** | **0.9491** | **0.9446** | **0.9563** | **0.9523** | **0.9532** |
| **39-class Augmentation v2 (2 epochs)** (`leaf_disease_mobilenetv2_39_aug_v2.keras`) | 0.8779 (87.79%) | 0.8774 | 0.8615 | 0.8440 | 0.9123 | 0.8779 | 0.8778 |

*Source: [three_way_summary.json](file:///c:/Users/kkt/Desktop/Plant-Leaf-Disease-Classification/outputs/model_comparison_39_aug_v2/three_way_summary.json)*

---

## 2. Focus-Class Comparison (Test Set)

| Class Name | Model | Precision | Recall | F1-Score | Support |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`Tomato___Early_blight`** | 39-class Baseline MobileNetV2 | 0.8145 | 0.6733 | 0.7372 | 150 |
| | **39-class Fine-Tuned MobileNetV2** | 0.6791 | **0.8467** | **0.7537** | 150 |
| | 39-class Augmentation v2 (2 epochs) | 0.7925 | 0.5600 | 0.6563 | 150 |
| **`Strawberry___Leaf_scorch`** | 39-class Baseline MobileNetV2 | 0.9940 | 0.9940 | 0.9940 | 167 |
| | 39-class Fine-Tuned MobileNetV2 | 0.9940 | 0.9940 | 0.9940 | 167 |
| | 39-class Augmentation v2 (2 epochs) | 0.9940 | 0.9940 | 0.9940 | 167 |

---

## 3. Continued Augmentation v2 Experiment (Validation Results Only)

* **Model:** `models/multiclass_39_aug_v2_cont/leaf_disease_mobilenetv2_39_aug_v2_cont.keras`
* **Training Summary:** Completed `6` continuation epochs (`lr = 5e-6`, last `20` non-BatchNorm layers unfrozen, balanced class weights), with the best checkpoint saved at **Epoch 4** and restored by `EarlyStopping(patience=3)`.
* **Best Validation Metrics (`8,300` validation images):**
  * **Best Checkpoint:** Epoch `4`
  * **Validation Accuracy:** **`90.29%`** (`0.9029`)
  * **Validation Loss:** **`0.2978`**
  * **Validation Macro F1:** **`0.8728`**

> [!IMPORTANT]
> **Not Evaluated on Test Set:** This continued Augmentation v2 model has **not** been evaluated on `dataset/all_classes_split/test/`. Its metrics above are **validation** results only and must not be compared directly as test-set scores.

*Sources: [training_history.csv](file:///c:/Users/kkt/Desktop/Plant-Leaf-Disease-Classification/outputs/multiclass_39_aug_v2_cont/training_history.csv), [experiment_config.json](file:///c:/Users/kkt/Desktop/Plant-Leaf-Disease-Classification/outputs/multiclass_39_aug_v2_cont/experiment_config.json)*

---

## 4. Interpretation & Application Model Selection

1. **Effect of Fine-Tuning:** Unfreezing the top 20 non-BatchNorm MobileNetV2 layers at `lr = 1e-5` for 2 epochs improved test accuracy from **94.71%** to **95.23%**, macro F1 from **0.9367** to **0.9446**, and `Tomato___Early_blight` recall from **0.6733** to **0.8467** (F1 `0.7372` → `0.7537`).
2. **Effect of Stronger Augmentation (`aug_v2`):** Introducing simultaneous brightness, contrast, saturation, hue, and translation perturbations lowered 2-epoch test accuracy to **87.79%** because 2 epochs at `lr = 1e-5` was too brief for the model to adapt. Continuing for 6 epochs (`aug_v2_cont`) recovered validation accuracy from **87.33%** to **90.29%** (val macro F1 **0.8728** at Epoch 4), though still below the fine-tuned model's clean-data validation accuracy (`95.47%`).
3. **Why `leaf_disease_mobilenetv2_39_ft.keras` Remains the Application Model:** It achieves the highest verified test-set performance across all overall metrics (**95.23%** accuracy, **0.9446** macro F1, **0.9532** weighted F1) and the strongest `Tomato___Early_blight` F1 (**0.7537**) while maintaining **0.9940** F1 on `Strawberry___Leaf_scorch`.
