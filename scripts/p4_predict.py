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

SEQ_LENGTH = 30
STRIDE = 15


def create_model_from_filename(stem_name, num_classes):
    """체크포인트 파일명 키워드에 따라 알맞은 모델 구조를 생성"""
    name = stem_name.lower()
    return ActionMLP(num_classes=num_classes)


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


def predict_all_probs(model, X, id_to_label):
    """전체 클래스의 평균 예측 확률 딕셔너리와 최고 확률 클래스명을 반환"""
    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)

    avg_probs = probabilities.mean(dim=0)
    probs_dict = {
        id_to_label[i]: float(avg_probs[i].item())
        for i in range(len(id_to_label))
    }
    top_label = max(probs_dict, key=probs_dict.get)
    return probs_dict, top_label


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}
    class_names = [id_to_label[i] for i in range(len(id_to_label))]
    num_classes = len(class_names)

    # 1. checkpoints 폴더에서 .pth 파일 최대 3개 로드
    ckpt_paths = sorted(MODEL_DIR.glob("*.pth"))[:3]
    if not ckpt_paths:
        print(f"체크포인트 파일이 없습니다: {MODEL_DIR}")
        return

    models = {}
    for path in ckpt_paths:
        model = create_model_from_filename(path.stem, num_classes).to(device)
        try:
            model.load_state_dict(
                torch.load(path, map_location=device, weights_only=True)
            )
            model.eval()
            models[path.stem] = model
        except RuntimeError:
            print(f"[건너뜀] 구조가 다른 체크포인트입니다: {path.name}")

    if not models:
        print("로드할 수 있는 호환 체크포인트가 없습니다.")
        return

    print(f"로드된 체크포인트 ({len(models)}개): {', '.join(models.keys())}")

    test_files = sorted(TEST_DIR.rglob("*.npz"))
    if not test_files:
        print(f"테스트 파일이 없습니다: {TEST_DIR}")
        return

    # 2. Viser GUI 패널 초기화 (모델별 × 전체 클래스별 확률 칸 생성)
    vis = PoseViser(fps=30)
    gui_file = vis.server.gui.add_text("File", initial_value="-", disabled=True)
    gui_true = vis.server.gui.add_text("True Label", initial_value="-", disabled=True)

    gui_probs = {name: {} for name in models}
    for name in models:
        for class_name in class_names:
            gui_probs[name][class_name] = vis.server.gui.add_text(
                f"[{name}] {class_name}",
                initial_value="-",
                disabled=True
            )

    # 3. 영상 선택 및 전체 클래스 확률 추론 루프
    while True:
        print("\n" + "=" * 55)
        print("테스트할 영상을 선택하세요 (종료: q)")
        for idx, path in enumerate(test_files, start=1):
            print(f"  [{idx:2d}] {path.relative_to(TEST_DIR)}")
        print("=" * 55)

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
            probs_dict, top_label = predict_all_probs(model, X, id_to_label)

            # 터미널 출력 (확률 높은 순으로 전체 클래스 나열)
            sorted_items = sorted(
                probs_dict.items(), key=lambda item: item[1], reverse=True
            )
            prob_str = " | ".join(
                f"{cls}: {prob * 100:.1f}%" for cls, prob in sorted_items
            )
            print(f"  - [{name}] {prob_str}")

            # 브라우저 Viser UI 업데이트 (클래스 고정 순서 유지)
            for class_name, prob in probs_dict.items():
                suffix = " (예측)" if class_name == top_label else ""
                gui_probs[name][class_name].value = f"{prob * 100:.1f}%{suffix}"

        print("\n브라우저에서 확인하세요. 다음 영상을 보려면 [Ctrl + C]를 누르세요.")
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()