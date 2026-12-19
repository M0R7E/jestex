# -*- coding: utf-8 -*-
"""ОПЦИОНАЛЬНО: CNN на PyTorch для изображений digits 8x8.

Требуется: pip install torch (см. requirements-optional.txt).
Этот файл не входит в основной run_all.py, потому что torch - тяжёлая зависимость.
Запуск: python extras/pytorch_cnn_digits.py

Что показано:
  - преобразование данных sklearn в тензоры и DataLoader;
  - свёрточная сеть (Conv2d -> ReLU -> MaxPool -> Linear);
  - цикл обучения с CrossEntropyLoss и Adam;
  - перевод в eval() и оценка accuracy на test.

Для реальных изображений (28x28 MNIST, 224x224 ImageNet) используют torchvision,
аугментации, BatchNorm и pretrained-модели (ResNet/EfficientNet) с fine-tuning.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

RANDOM_STATE = 42
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SmallCNN(nn.Module):
    """Простая CNN: два свёрточных блока + классификатор."""

    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8 -> 4x4
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 4x4 -> 2x2
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 2 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def main() -> None:
    X, y = load_digits(return_X_y=True)
    # Масштабируем пиксели в [0, 1] и добавляем размерность канала (N, 1, 8, 8)
    X = (X / 16.0).reshape(-1, 1, 8, 8).astype(np.float32)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)
    )
    test_ds = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long)
    )
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    model = SmallCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 8
    for epoch in range(1, epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * len(xb)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += len(xb)
        print(f"эпоха {epoch:2d}: loss={loss_sum / total:.3f}, train_acc={correct / total:.3f}")

    # ВАЖНО: перед предсказанием переводим модель в eval() (выключает dropout)
    model.eval()
    preds = []
    with torch.no_grad():
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
        for xb, _ in test_loader:
            logits = model(xb.to(device))
            preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    print(f"Test accuracy CNN: {accuracy_score(y_test, preds):.3f}")


if __name__ == "__main__":
    main()
