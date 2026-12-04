from pathlib import Path
import sys
import json
from importlib import import_module

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.viser_test import PoseViser

ActionMLP = import_module("p3_train_mlp").ActionMLP

MODEL_DIR = ROOT / "checkpoints"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_DIR = ROOT / "data" / "test_keypoints"

MAX_MODELS = 5
SEQ_LENGTH = 30
STRIDE = 15


def load_raw_keypoints(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(
        data,
        columns=["frame", "landmark", "x", "y", "z", "visibility"]
    )
    frames = []
    for _, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        points = group[["x", "y", "z"]].to_numpy(dtype=np.float32)
        if points.shape == (33, 3):
            frames.append(points)
    return np.asarray(frames, dtype=np.float32)


def create_sequences(motion):
    sequences = []
    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))
    if not sequences:
        raise ValueError("Video is shorter than 30 detected frames.")
    return np.asarray(sequences, dtype=np.float32)


def predict_action(model, X, id_to_label):
    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)

    avg_probs = probabilities.mean(dim=0)
    pred_id = avg_probs.argmax().item()
    pred_label = id_to_label[pred_id]
    confidence = float(avg_probs[pred_id].item())
    return pred_label, confidence


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}
    num_classes = len(labels)

    # 1. checkpoints 폴더에서 .pth 파일 최대 5개 로드
    ckpt_paths = sorted(MODEL_DIR.glob("*.pth"))[:MAX_MODELS]
    if not ckpt_paths:
        print(f"체크포인트 파일이 없습니다: {MODEL_DIR}")
        return

    models = {}
    for path in ckpt_paths:
        model = ActionMLP(num_classes=num_classes).to(device)
        try:
            model.load_state_dict(
                torch.load(path, map_location=device, weights_only=True)
            )
            model.eval()
            models[path.stem] = model
        except RuntimeError:
            print(f"[건너뜀] ActionMLP와 구조가 다른 체크포인트입니다: {path.name}")

    if not models:
        print("로드할 수 있는 호환 체크포인트가 없습니다.")
        return

    print(f"로드된 체크포인트 ({len(models)}개): {', '.join(models.keys())}")

    test_files = sorted(TEST_DIR.rglob("*.npz"))
    if not test_files:
        print(f"테스트 파일이 없습니다: {TEST_DIR}")
        return

    # 2. Viser GUI 패널에 로드된 모델 수만큼 결과 칸 동적 생성
    vis = PoseViser(fps=30)
    gui_file = vis.server.gui.add_text("File", initial_value="-", disabled=True)
    gui_true = vis.server.gui.add_text("True Label", initial_value="-", disabled=True)

    gui_models = {}
    for name in models:
        gui_models[name] = vis.server.gui.add_text(
            name, initial_value="-", disabled=True
        )

    # 3. 선택 및 다중 모델 동시 추론 루프
    while True:
        print("\n" + "=" * 50)
        print("테스트할 영상을 선택하세요 (종료: q)")
        for idx, path in enumerate(test_files, start=1):
            print(f"  [{idx:2d}] {path.relative_to(TEST_DIR)}")
        print("=" * 50)

        choice = input("번호 입력 > ").strip().lower()
        if choice == "q":
            print("종료합니다.")
            break
        if not choice.isdigit() or not (1 <= int(choice) <= len(test_files)):
            print("올바른 번호를 입력해주세요.")
            continue

        selected_path = test_files[int(choice) - 1]
        true_label = selected_path.parent.name

        try:
            motion = load_raw_keypoints(selected_path)
            sequences = create_sequences(motion)
        except ValueError as e:
            print(f"[건너뜀] {e}")
            continue

        X = torch.from_numpy(sequences).to(device)

        print(f"\n파일: {selected_path.name} (정답: {true_label})")
        gui_file.value = selected_path.name
        gui_true.value = true_label

        for name, model in models.items():
            pred, conf = predict_action(model, X, id_to_label)
            print(f"  - {name:<22}: {pred} ({conf * 100:.1f}%)")
            gui_models[name].value = f"{pred} ({conf * 100:.1f}%)"

        print("\n브라우저에서 확인하세요. 다음 영상을 보려면 [Ctrl + C]를 누르세요.")
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()