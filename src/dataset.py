#200201049 Kağan Can Kaba

import os
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets


CLASS_NAMES = [
    'HATCHBACK',
    'MICRO',
    'OPEN_WHEEL',
    'PICKUP',
    'SEDAN',
    'STATION_WAGON',
    'SUV',
    'VAN'
]

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def get_dataloaders(data_dir='data/dataset', batch_size=32, val_split=0.2, num_workers=2):
    """
    Veri setini yükler, train/validation olarak böler ve DataLoader döndürür.
    
    Args:
        data_dir: Veri seti klasörü
        batch_size: Her iterasyonda işlenecek görsel sayısı
        val_split: Validation için ayrılacak oran (0.2 = %20)
        num_workers: Paralel veri yükleme için worker sayısı
    
    Returns:
        train_loader, val_loader, class_names
    """

    full_dataset = datasets.ImageFolder(root=data_dir, transform=train_transform)

    total_size = len(full_dataset)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # Tekrarlanabilirlik için sabit seed
    )

    val_dataset.dataset = datasets.ImageFolder(root=data_dir, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    class_names = full_dataset.classes
    print(f'Toplam gorsel: {total_size}')
    print(f'Train: {train_size} | Validation: {val_size}')
    print(f'Siniflar: {class_names}')

    return train_loader, val_loader, class_names


if __name__ == '__main__':
    train_loader, val_loader, class_names = get_dataloaders()
    images, labels = next(iter(train_loader))
    print(f'Batch boyutu: {images.shape}')
    print(f'Label ornegi: {labels[:5]}')