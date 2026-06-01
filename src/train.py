import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt

from dataset import get_dataloaders
from model import get_model


def run_epoch(model, train_loader, val_loader, criterion, optimizer, device, epoch, total_epochs):
    """
    Tek bir epoch'u çalıştırır — train ve validation aşamalarını içerir.
    """

    model.train()
    train_loss, train_correct, train_total = 0, 0, 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        train_total += labels.size(0)
        train_correct += predicted.eq(labels).sum().item()

    model.eval()
    val_loss, val_correct, val_total = 0, 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()

    metrics = {
        'train_loss': train_loss / len(train_loader),
        'val_loss':   val_loss / len(val_loader),
        'train_acc':  100 * train_correct / train_total,
        'val_acc':    100 * val_correct / val_total,
    }

    print(f'Epoch [{epoch+1:02d}/{total_epochs}] '
          f'Train Loss: {metrics["train_loss"]:.4f} | Train Acc: {metrics["train_acc"]:.2f}% | '
          f'Val Loss: {metrics["val_loss"]:.4f} | Val Acc: {metrics["val_acc"]:.2f}%')

    return model, metrics


def train(data_dir='data/dataset', batch_size=32, num_epochs=20, learning_rate=0.001, patience=5):
    """
    İki aşamalı eğitim:
    Aşama 1 — Sadece son katman (5 epoch, yüksek lr)
    Aşama 2 — Tüm katmanlar açık, fine-tuning (20 epoch, düşük lr)
    """

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Cihaz: {device}')

    train_loader, val_loader, class_names = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size
    )

    model = get_model(num_classes=len(class_names), device=device)
    criterion = nn.CrossEntropyLoss()
    os.makedirs('models', exist_ok=True)
    best_model_path = 'my_model.pth'

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    print('\nAsama 1: Sadece son katman egitiliyor (5 epoch)...')
    print('-' * 60)

    optimizer = Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=1e-4
    )
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)
    best_val_loss = float('inf')

    for epoch in range(5):
        model, metrics = run_epoch(
            model, train_loader, val_loader,
            criterion, optimizer, device, epoch, 5
        )
        train_losses.append(metrics['train_loss'])
        val_losses.append(metrics['val_loss'])
        train_accs.append(metrics['train_acc'])
        val_accs.append(metrics['val_acc'])
        scheduler.step()

        if metrics['val_loss'] < best_val_loss:
            best_val_loss = metrics['val_loss']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'class_names': class_names
            }, best_model_path)
            print(f'  --> Model kaydedildi (val_loss: {best_val_loss:.4f})')

    print('\nAsama 2: Fine-tuning — tum katmanlar acik (max 20 epoch)...')
    print('-' * 60)

    for param in model.parameters():
        param.requires_grad = True

    optimizer = Adam(
        model.parameters(),
        lr=learning_rate * 0.1,
        weight_decay=1e-4
    )
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(num_epochs):
        model, metrics = run_epoch(
            model, train_loader, val_loader,
            criterion, optimizer, device, epoch, num_epochs
        )
        train_losses.append(metrics['train_loss'])
        val_losses.append(metrics['val_loss'])
        train_accs.append(metrics['train_acc'])
        val_accs.append(metrics['val_acc'])
        scheduler.step()

        if metrics['val_loss'] < best_val_loss:
            best_val_loss = metrics['val_loss']
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'class_names': class_names
            }, best_model_path)
            print(f'  --> Model kaydedildi (val_loss: {best_val_loss:.4f})')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'\nEarly stopping! {patience} epoch boyunca iyilesme olmadi.')
                break

    print('\nEgitim tamamlandi!')
    save_plots(train_losses, val_losses, train_accs, val_accs)


def save_plots(train_losses, val_losses, train_accs, val_accs):
    """Loss ve Accuracy grafiklerini ayrı ayrı kaydeder."""

    os.makedirs('results', exist_ok=True)
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss')
    plt.plot(epochs, val_losses, 'r-', linewidth=2, label='Validation Loss')
    plt.title('Training & Validation Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('results/loss_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('Loss grafigi kaydedildi: results/plots/loss_curve.png')

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accs, 'b-', linewidth=2, label='Training Accuracy')
    plt.plot(epochs, val_accs, 'r-', linewidth=2, label='Validation Accuracy')
    plt.title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('results/accuracy_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('Accuracy grafigi kaydedildi: results/plots/accuracy_curve.png')


if __name__ == '__main__':
    train(
        data_dir='data/dataset',
        batch_size=32,
        num_epochs=20,
        learning_rate=0.001,
        patience=11
    )