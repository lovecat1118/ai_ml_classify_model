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

# 학습 스크립트 파일명이 다르다면 아래 이름을 맞춰주세요
ActionMLP = import_module("p3_train_mlp").ActionMLP

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_DIR = ROOT / "data" / "test_keypoints"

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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 라벨 및 모델 로드 (최초 1회만)
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}

    model = ActionMLP(num_classes=len(labels)).to(device)
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    # 2. 테스트 파일 전체 스캔
    test_files = sorted(TEST_DIR.rglob("*.npz"))
    if not test_files:
        print(f"테스트 파일이 없습니다: {TEST_DIR}")
        return

    # 3. Viser 서버 및 GUI 초기화 (최초 1회만)
    vis = PoseViser(fps=30)
    gui_file = vis.server.gui.add_text("File", initial_value="-", disabled=True)
    gui_true = vis.server.gui.add_text("True Label", initial_value="-", disabled=True)
    gui_pred = vis.server.gui.add_text("Predicted Action", initial_value="-", disabled=True)
    gui_conf = vis.server.gui.add_number("Confidence", initial_value=0.0, disabled=True)

    # 4. 선택 반복 루프
    while True:
        print("\n" + "=" * 50)
        print("테스트할 영상을 선택하세요 (종료: q)")
        for idx, path in enumerate(test_files, start=1):
            rel = path.relative_to(TEST_DIR)
            print(f"  [{idx:2d}] {rel}")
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
        with torch.no_grad():
            logits = model(X)
            probabilities = torch.softmax(logits, dim=1)

        avg_probabilities = probabilities.mean(dim=0)
        predicted_id = avg_probabilities.argmax().item()
        predicted_label = id_to_label[predicted_id]
        confidence = float(avg_probabilities[predicted_id].item())

        # 터미널 출력
        print(f"\n파일: {selected_path.name}")
        print(f"실제 라벨: {true_label} | 예측 결과: {predicted_label} ({confidence:.4f})")
        for i, prob in enumerate(avg_probabilities):
            print(f"  - {id_to_label[i]}: {prob.item():.4f}")

        # 3D 뷰어 GUI 업데이트 및 재생
        gui_file.value = selected_path.name
        gui_true.value = true_label
        gui_pred.value = predicted_label
        gui_conf.value = confidence

        print("\n브라우저에서 확인하세요. 다음 영상을 보려면 [Ctrl + C]를 누르세요.")
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()