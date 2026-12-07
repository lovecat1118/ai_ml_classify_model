from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_FILENAME = "best_mlp_upgrade2.pth"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 80
LEARNING_RATE = 0.001
MAX_ROT_DEG = 100.0   # 좌우 -100° ~ +100° Y축 회전 증강
MIN_SPEED_RATIO = 0.5 # 최소 0.5배속(느린 동작)까지 속도 증강


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=3):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def augment_y_rotation(X, max_angle_deg=MAX_ROT_DEG):
    """3D 월드 좌표(x, y, z)를 Y축 기준으로 랜덤 회전."""
    orig_shape = X.shape
    B = orig_shape[0]
    coords = X.reshape(B, -1, 33, 3)

    angles = (torch.rand(B, 1, 1, device=X.device) * 2.0 - 1.0) * float(np.deg2rad(max_angle_deg))
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    x = coords[..., 0]
    y = coords[..., 1]
    z = coords[..., 2]

    new_x = x * cos_a - z * sin_a
    new_z = x * sin_a + z * cos_a

    rotated = torch.stack([new_x, y, new_z], dim=-1)
    return rotated.reshape(orig_shape)


def augment_speed(X, min_ratio=MIN_SPEED_RATIO, prob=0.5):
    """클립의 일부 구간만 잘라 30프레임으로 선형 보간해 느린 동작(0.5x~1.0x) 시뮬레이션."""
    orig_shape = X.shape
    B = orig_shape[0]
    flat = X.reshape(B, 30, 99)
    out = flat.clone()

    for i in range(B):
        if torch.rand(1).item() < prob:
            sub_len = int(torch.randint(int(30 * min_ratio), 30, (1,)).item())
            start = int(torch.randint(0, 30 - sub_len + 1, (1,)).item())
            seg = flat[i, start:start + sub_len].transpose(0, 1).unsqueeze(0)
            stretched = F.interpolate(seg, size=30, mode="linear", align_corners=True)
            out[i] = stretched.squeeze(0).transpose(0, 1)

    return out.reshape(orig_shape)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    # 클래스 불균형 보정 가중치 (제곱근으로 완화해 rotation/raiseArms 양쪽 과쏠림 방지)
    num_classes = int(len(np.unique(y_train)))
    class_counts = np.bincount(y_train, minlength=num_classes)
    class_weights = np.sqrt(len(y_train) / (num_classes * class_counts))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    print("Num classes:", num_classes)
    print("Train clip counts per class:", class_counts.tolist())
    print("Class weights (sqrt):", [round(w, 3) for w in class_weights.tolist()])

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    model = ActionMLP(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = -1.0
    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            # 1) 3D Y축 회전 증강 + 2) 느린 동작 속도 증강
            X = augment_y_rotation(X, max_angle_deg=MAX_ROT_DEG)
            X = augment_speed(X, min_ratio=MIN_SPEED_RATIO, prob=0.5)

            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()

        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                logits = model(X)
                loss = criterion(logits, y)
                val_loss += loss.item() * len(y)
                val_correct += (logits.argmax(dim=1) == y).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)
        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_DIR / MODEL_FILENAME)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f} (Val Loss: {best_val_loss:.4f})")


if __name__ == "__main__":
    main()