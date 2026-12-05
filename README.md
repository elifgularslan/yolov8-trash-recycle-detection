# ♻️ Multi-Class Waste & Recyclable Object Detection with YOLOv8

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-orange.svg)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-green.svg)
![Dataset](https://img.shields.io/badge/Roboflow-Trash%20%26%20Recycle-purple.svg)

An end-to-end multi-class object detection system fine-tuned on **YOLOv8n** to classify and localize seven categories of recyclable, general, and hazardous waste.

- 📄 **Full Executed Report (PDF):** [View Report (PDF)](./report.pdf)
- 📓 **Jupyter / Colab Notebook:** [trash_recycle_detection_yolov8.ipynb](./trash_recycle_detection_yolov8.ipynb)
- 📦 **Dataset Source:** [Roboflow Universe — Trash & Recycle (`dtu2/trash-recycle-tttgn`, v1)](https://universe.roboflow.com/dtu2/trash-recycle-tttgn)

---

## 📌 Project Overview

Automated solid-waste sorting requires recognizing objects under varying illumination, background clutter, reflections, and physical deformations. In this project, a COCO-pretrained **YOLOv8n** detector was fine-tuned on **9,072 annotated images** across 7 waste classes, strictly split into independent training, validation, and held-out test sets.

### Dataset Summary

| Split      | Images | Active Images / Instances  |
| ---------- | -----: | -------------------------- |
| Training   |  7,986 | 7,978 active images        |
| Validation |    628 | 627 images / 1,189 objects |
| Test       |    458 | 458 images / 703 objects   |

**Classes (7):** `Cardboard`, `Dangerous` (batteries, accumulators, sharp blades), `Glass`, `Metal`, `Other Garbage`, `Paper`, `Plastic`.

<details>
<summary>🖼️ View Ground-Truth Training Samples</summary>

![Training Samples](./assets/training_samples.png)

</details>

---

## ⚙️ Model & Training Configuration

| Parameter        | Value                                                  |
| ---------------- | ------------------------------------------------------ |
| Architecture     | YOLOv8n (`yolov8n.pt`, Pretrained on MS COCO)          |
| Epochs           | 20 (`close_mosaic=10`)                                 |
| Batch Size       | 32                                                     |
| Image Resolution | 640 × 640                                              |
| Optimizer        | AdamW (`lr0=0.001`, `lrf=0.01`, `weight_decay=0.0005`) |
| Hardware         | NVIDIA Tesla T4 GPU (Google Colab, AMP enabled)        |

---

## 📊 Evaluation Results

### Overall Performance

| Evaluation Split | Images | Instances | Precision | Recall | mAP@50 | mAP@50–95 |
| ---------------- | -----: | --------: | --------: | -----: | -----: | --------: |
| Validation       |    627 |     1,189 |     0.861 |  0.768 |  0.835 |     0.699 |
| Test (Held-Out)  |    458 |       703 |     0.890 |  0.810 |  0.899 |     0.752 |

### Class-wise Performance

| Class         | Val mAP@50 | Val mAP@50–95 | Test mAP@50–95 | Key Characteristic                |
| ------------- | ---------: | ------------: | -------------: | --------------------------------- |
| Other Garbage |      0.990 |         0.882 |          0.782 | Distinct bag/waste contours       |
| Metal         |      0.938 |         0.857 |          0.827 | Rigid cylindrical cans and tins   |
| Plastic       |      0.941 |         0.836 |          0.837 | Best test localization            |
| Glass         |      0.954 |         0.807 |          0.828 | High accuracy; slight glare       |
| Paper         |      0.730 |         0.556 |          0.658 | Crumpled and folded boundaries    |
| Dangerous     |      0.763 |         0.557 |          0.602 | High diversity (batteries/blades) |
| Cardboard     |      0.525 |         0.394 |          0.732 | Flat boxes blend into background  |

---

## 📈 Training Curves & Diagnostic Plots

### Training vs. Validation Loss Curves
All three loss components (`box_loss`, `cls_loss`, `dfl_loss`) decrease smoothly across 20 epochs without upward divergence, confirming **no signs of overfitting**.

![Training and Validation Loss Curves](./assets/loss_curves.png)

### Precision–Recall Curve & Normalized Confusion Matrix

| Precision–Recall Curve (Validation) | Normalized Confusion Matrix (Validation) |
| :---------------------------------: | :--------------------------------------: |
| ![PR Curve](./assets/pr_curve.png)  | ![Confusion Matrix](./assets/confusion_matrix.png) |

---

## 🎯 Test Inference Predictions

Visual inference on 5 randomly sampled test images (`seed=7`, `conf=0.25`):

![Test Predictions](./assets/test_predictions.png)

---

## 🔍 Key Findings

- **Strong Generalization & No Overfitting:** Training and validation losses decreased smoothly over 20 epochs, and held-out test performance reached **0.899 mAP@50** and **0.752 mAP@50–95**.
- **Best vs. Hardest Classes:** Rigid categories (**Other Garbage, Metal, Plastic, Glass**) achieved the highest precision and tightest localization, while deformable (**Cardboard, Paper**) and visually diverse (**Dangerous**) classes were more challenging.
- **Common Errors:** Background false positives (mainly Cardboard/Dangerous), missed flattened Cardboard boxes, low confidence on thin reflective objects (e.g., knife blade at `0.44`), and minor confusion between visually similar materials (`Paper` ↔ `Cardboard`, `Glass` ↔ `Plastic`).

---

## 🚀 How to Run

1. Open `trash_recycle_detection_yolov8.ipynb` in **Google Colab** (select **Runtime → Change runtime type → T4 GPU**).
2. Replace `"YOUR_API_KEY"` in the first cell with your personal [Roboflow](https://roboflow.com/) API key.
3. Run all cells sequentially to download the dataset, train YOLOv8n, generate evaluation plots, and run test inference.

---

## 🔮 Future Work

- Train higher-capacity variants (`YOLOv8s` / `YOLOv8m`) for 50–100 epochs.
- Collect additional samples and balance challenging categories (`Dangerous`, `Paper`, `Cardboard`).
- Standardize mixed polygon/box annotations and export weights (ONNX/TensorRT) for real-time waste sorting deployment.

---

## 👩‍💻 Author

**Elif Gül Arslan**  
Deep Learning — Object Detection Project (2026)
