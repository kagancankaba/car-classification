# Car Body Type Classifier

A deep learning model that classifies car images into 8 body types using EfficientNet-B0 with transfer learning. Achieves **87.25% accuracy** on the validation set.

![Interface](screenshots/interface.png)

## Classes

| # | Class | # | Class |
|---|-------|---|-------|
| 1 | SUV | 5 | Sedan |
| 2 | Van | 6 | Station Wagon |
| 3 | Open Wheel (F1) | 7 | Hatchback |
| 4 | Micro | 8 | Pick-up |

## Results

| Metric | Macro Avg | Weighted Avg |
|--------|-----------|--------------|
| Accuracy | — | 87.25% |
| F1-Score | 0.8664 | 0.8725 |
| Precision | 0.8673 | 0.8758 |
| Recall | 0.8693 | 0.8725 |

### Training Curves & Confusion Matrix

<p align="center">
  <img src="results/loss_curve.png" width="45%"/>
  <img src="results/accuracy_curve.png" width="45%"/>
</p>

<p align="center">
  <img src="results/confusion_matrix.png" width="60%"/>
</p>

## Model

- **Architecture:** EfficientNet-B0 (pretrained on ImageNet)
- **Training strategy:** Two-phase — feature extraction (5 epochs) → fine-tuning (all layers, 20 epochs)
- **Model size:** ~16 MB
- **Hardware:** NVIDIA RTX 4060 Ti

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=flat)

- **Deep Learning:** PyTorch, torchvision
- **Web Interface:** Gradio
- **Evaluation:** scikit-learn, matplotlib, seaborn

## Project Structure

```
car-classification/
├── app.py              # Gradio web interface
├── my_model.pth        # Trained model weights
├── requirements.txt    # Dependencies
├── src/
│   ├── dataset.py      # Data loading & augmentation
│   ├── model.py        # EfficientNet-B0 architecture
│   ├── train.py        # Training loop with early stopping
│   └── evaluate.py     # Metrics & confusion matrix
├── results/
│   ├── loss_curve.png
│   ├── accuracy_curve.png
│   └── confusion_matrix.png
└── screenshots/
    └── interface.png
```

## Setup & Usage

```bash
# Clone the repository
git clone https://github.com/kagancankaba/car-classification.git
cd car-classification

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Run the web interface
python app.py
```

Then open `http://127.0.0.1:7860` in your browser.

## Training

To retrain the model from scratch, first prepare your dataset in the following structure:

```
data/dataset/
├── SUV/
├── VAN/
├── STATION_WAGON/
├── MICRO/
├── OPEN_WHEEL/
├── SEDAN/
├── HATCHBACK/
└── PICKUP/
```

Dataset sources used:
- [Cars Body Type Cropped](https://www.kaggle.com/datasets/ademboukhris/cars-body-type-cropped) — Kaggle
- [Stanford Car Body Type Data](https://www.kaggle.com/datasets/mayurmahurkar/stanford-car-body-type-data) — Kaggle
- [F1 Car Image Dataset](https://www.kaggle.com/datasets/maruson/f1-dataset-by-2ai-bait) — Kaggle
- Micro class images collected manually from the web (Citroen Ami, Smart Fortwo, Fiat 500, etc.)

```bash
python src/train.py
python src/evaluate.py
```
