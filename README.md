# Plant Leaf Disease Triage App

An end-to-end deep learning web application that classifies **15 plant leaf disease and healthy classes** across bell pepper, potato, and tomato using a fine-tuned **MobileNetV2** model, served via a **FastAPI** backend on **Render** and a dark-themed **HTML/CSS/JS** frontend on **Vercel**.

## Model Progression & Results

Trained on the **PlantVillage** dataset (`emmarex/plantdisease`, 20,639 images split **70% train / 15% val / 15% test** with `seed=42`, evaluated on **3,109** held-out test images).

| Stage | Architecture | Test Accuracy | Notes |
| --- | --- | --- | --- |
| Baseline | 3-layer CNN (from scratch) | **79.86%** | 95,183 params, 10 epochs |
| Transfer Learning | MobileNetV2 (frozen backbone) | **89.35%** | Internal augmentation + ImageNet weights |
| Fine-Tuned (Final) | MobileNetV2 (last 30 layers unfrozen) | **95.18%** | `Adam(5e-5)`, `ReduceLROnPlateau`, `EarlyStopping` |

- **Macro F1-score:** `0.9454` (weighted F1: `0.9515`)
- **Rare class resilience:** `Potato___healthy` (24 test images) achieved **`0.9388` F1**

## Error Analysis

Most classes scored above `0.93` F1, with two visually similar tomato diseases accounting for the primary confusion:

- **`Tomato_Early_blight`:** `0.9444` precision / `0.6800` recall (`0.7907` F1)
- **`Tomato__Target_Spot`:** `0.7652` precision / `0.9528` recall (`0.8487` F1)

Both diseases produce dark brown concentric ("target") lesions on tomato leaves. Moving to higher input resolution (`300×300`) or an `EfficientNetB0` backbone is the natural next step for separating these fine-grained patterns.

## Evaluation Visuals

### Confusion Matrix
![Confusion Matrix](assets/Confusion-Matrix.png)

### Grad-CAM Explainability
Red/yellow hotspots focus directly on the bacterial spot lesions rather than the background (`100.00%`, `99.95%`, and `99.98%` confidence on held-out `Pepper__bell___Bacterial_spot` leaves).

![Grad-CAM Heatmaps](assets/Grad-CAM.png)

## Tech Stack

- **ML / DL:** TensorFlow / Keras 3, MobileNetV2, NumPy, Pillow, Matplotlib, Seaborn, Scikit-learn
- **Backend:** FastAPI, Uvicorn, `tensorflow-cpu`, `python-multipart`
- **Frontend:** Vanilla HTML/CSS/JS (drag-and-drop upload, top-3 probability bars, live `/health` status indicator)
- **Hosting:** Render (API) · Vercel (Frontend)

## Repository Structure

```text
plant-leaf-disease-triage/
├── assets/
│   ├── Confusion-Matrix.png
│   └── Grad-CAM.png
├── frontend/
│   └── index.html
├── notebooks/
│   ├── 01_eda_and_split.ipynb
│   └── 02_baseline_cnn.ipynb
├── samples/
│   ├── Pepper__bell___Bacterial_spot.JPG
│   ├── Potato___healthy.JPG
│   └── Tomato_Late_blight.JPG
├── .gitignore
├── class_names.json
├── main.py
├── plant_disease_mobilenetv2.keras
├── requirements.txt
└── README.md
