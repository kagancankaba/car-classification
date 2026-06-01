import torch
import torch.nn as nn
from torchvision import models


def get_model(num_classes=8, device='cuda'):
    """
    EfficientNet-B0 modelini transfer learning için hazırlar.
    
    ImageNet'te önceden eğitilmiş ağırlıkları kullanır.
    Son katmanı 8 sınıfa göre değiştirir.
    
    Args:
        num_classes: Tahmin edilecek sınıf sayısı (bizim için 8)
        device: 'cuda' (GPU) veya 'cpu'
    
    Returns:
        model: Eğitime hazır model
    """

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    for param in model.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes)
    )

    for param in model.classifier.parameters():
        param.requires_grad = True

    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Toplam parametre: {total_params:,}')
    print(f'Egitilecek parametre: {trainable_params:,}')

    return model


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Kullanilan cihaz: {device}')
    model = get_model(num_classes=8, device=device)
    print(model.classifier)