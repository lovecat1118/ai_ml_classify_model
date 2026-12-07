from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_FILENAME = "best_mlp_upgrade.pth"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 60          # 회전 증강으로 다양한 각도를 학습하도록 30 -> 60으로 확장
LEARNING_RATE = 0.001
MAX_ROT_DEG = 100.0  # 좌우 -100도 ~ +100도 범위로 Y축 회전 증강 (45°, 90° 모두 커버)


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
    """
    MediaPipe 3D 월드 좌표(x, y, z)를 수직축(Y축) 기준으로 랜덤 회전.
    한 클립(30프레임) 전체에 동일한 각도를 적용해 동작 궤적은 유지하면서 촬영 각도만 변경함.
    """
    orig_shape = X.shape
    B = orig_shape[0]
    coords = X.reshape(B, -1, 33, 3)

    # 샘플마다 -max_angle_deg ~ +max_angle_deg 사이의 랜덤 각도(라디안) 생성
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


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    # 1. 클래스 개수 및 클래스 불균형 보정 가중치 계산
    num_classes = int(len(np.unique(y_train)))
    class_counts = np.bincount(y_train, minlength=num_classes)
    class_weights = len(y_train) / (num_classes * class_counts)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    print("Num classes:", num_classes)
    print("Train clip counts per class:", class_counts.tolist())
    print("Class weights:", [round(w, 3) for w in class_weights.tolist()])

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    model = ActionMLP(num_classes=num_classes).to(device)

    # 2. 소수 클래스(circle, raiseArms) 오분류 페널티 강화
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    best_val_loss = float("inf")

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            # 3. 학습 배치에만 3D Y축 회전 증강 적용
            X = augment_y_rotation(X, max_angle_deg=MAX_ROT_DEG)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation (증강 없이 원본 검증셋으로 평가)
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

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

        # Val Acc가 더 높거나, 동점일 때 Val Loss가 더 낮으면 저장
        if (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_DIR / MODEL_FILENAME
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f} (Val Loss: {best_val_loss:.4f})")


if __name__ == "__main__":
    main()