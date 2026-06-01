import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score
)

from dataset import get_dataloaders
from model import get_model


def evaluate(data_dir='data/dataset', model_path='my_model.pth', batch_size=32):
    """
    Kaydedilmiş modeli validation seti üzerinde değerlendirir.
    Metrikler ve grafikler hesaplanır, kaydedilir.
    """

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Cihaz: {device}')

    _, val_loader, class_names = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size
    )

    model = get_model(num_classes=len(class_names), device=device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f'Model yuklendi: {model_path}')

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average='macro')
    f1_weighted = f1_score(all_labels, all_preds, average='weighted')
    precision_macro = precision_score(all_labels, all_preds, average='macro')
    precision_weighted = precision_score(all_labels, all_preds, average='weighted')
    recall_macro = recall_score(all_labels, all_preds, average='macro')
    recall_weighted = recall_score(all_labels, all_preds, average='weighted')

    print('\n' + '='*60)
    print('GENEL METRİKLER')
    print('='*60)
    print(f'Accuracy:           {accuracy:.4f} ({accuracy*100:.2f}%)')
    print(f'F1 (macro):         {f1_macro:.4f}')
    print(f'F1 (weighted):      {f1_weighted:.4f}')
    print(f'Precision (macro):  {precision_macro:.4f}')
    print(f'Precision (weighted): {precision_weighted:.4f}')
    print(f'Recall (macro):     {recall_macro:.4f}')
    print(f'Recall (weighted):  {recall_weighted:.4f}')

    print('\n' + '='*60)
    print('SINIF BAZLI METRİKLER')
    print('='*60)
    print(classification_report(all_labels, all_preds, target_names=class_names))

    save_confusion_matrix(all_labels, all_preds, class_names)

    return accuracy, f1_macro


def save_confusion_matrix(all_labels, all_preds, class_names):
    """Normalize edilmiş confusion matrix oluşturur ve kaydeder."""

    os.makedirs('results', exist_ok=True)

    cm = confusion_matrix(all_labels, all_preds)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0,
        vmax=1
    )
    plt.title('Normalized Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('Confusion matrix kaydedildi: results/plots/confusion_matrix.png')


if __name__ == '__main__':
    evaluate(
        data_dir='data/dataset',
        model_path='my_model.pth',
        batch_size=32
    )