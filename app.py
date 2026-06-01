import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import gradio as gr
from torchvision import transforms, models
import torch.nn as nn


# --- MODEL YÜKLEME ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_PATH = 'my_model.pth'
CLASS_NAMES = [
    'HATCHBACK', 'MICRO', 'OPEN_WHEEL',
    'PICKUP', 'SEDAN', 'STATION_WAGON', 'SUV', 'VAN'
]

def load_model():
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, len(CLASS_NAMES))
    )
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()
print(f'Model yuklendi — Cihaz: {DEVICE}')

# --- TRANSFORM ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --- TAHMİN FONKSİYONU ---
def predict(image):
    if image is None:
        return {}

    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    confidence_scores = {
        CLASS_NAMES[i]: float(f"{float(probabilities[i]) * 100:.2f}") / 100
        for i in range(len(CLASS_NAMES))
    }

    return confidence_scores


# --- GRADIO ARAYÜZÜ ---
with gr.Blocks(title="Car Body Type Classifier", css=".footer {display: none !important}") as demo:

    gr.Markdown("""
    # Car Body Type Classifier
    Upload a car image and the model will predict its body type.
    
    **Supported classes:** HATCHBACK, MICRO, OPEN WHEEL, PICKUP, SEDAN, STATION WAGON, SUV, VAN
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                type='pil',
                label='Upload Car Image',
                sources=['upload', 'clipboard']
            )
            predict_btn = gr.Button(
                value='Tahmin Yap',
                variant='primary',
                size='lg'
            )

        with gr.Column(scale=1):
            confidence_output = gr.Label(
                label='Prediction Result',
                num_top_classes=8
            )

    predict_btn.click(
        fn=predict,
        inputs=image_input,
        outputs=confidence_output
    )



if __name__ == '__main__':
    demo.launch(share=False)