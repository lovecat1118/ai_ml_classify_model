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

ActionMLP = import_module("p3_train_mlp").ActionMLP
# 다른 모델 아키텍처도 함께 쓰려면 아래 주석을 해제해 import하세요
# ActionLSTM = import_module("p3_train_lstm").ActionLSTM

MODEL_DIR = ROOT / "checkpoints"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_DIR = ROOT / "data" / "test_keypoints"

MAX_MODELS = 5
SEQ_LENGTH = 30
STRIDE = 15

# 터미널 표 출력 설정 (생략 방지 및 한글 너비 정렬)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
pd.set_option("display.unicode.east_asian_width", True)


def create_model_from_filename(stem_name, num_classes):
    name = stem_name.lower()
    # if "lstm" in name:
    #     return ActionLSTM(num_classes=num_classes)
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
        raise ValueError("30프레임 미만 영상")
    return np.asarray(sequences, dtype=np.float32)


def predict_all_probs(model, X, id_to_label):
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

    # 1. 체크포인트 최대 5개 로드
    ckpt_paths = sorted(MODEL_DIR.glob("*.pth"))[:MAX_MODELS]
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

    # 2. 테스트 영상 전체 미리 로드 (모델이 여러 개여도 한 번만 읽음)
    test_files = sorted(TEST_DIR.rglob("*.npz"))
    if not test_files:
        print(f"테스트 파일이 없습니다: {TEST_DIR}")
        return

    samples = []
    for path in test_files:
        try:
            motion = load_raw_keypoints(path)
            sequences = create_sequences(motion)
            X = torch.from_numpy(sequences).to(device)
            samples.append((path.name, path.parent.name, X))
        except ValueError as e:
            print(f"[건너뜀] {path.name}: {e}")

    # 3. 모델별 전체 테스트 결과 표 출력
    for model_name, model in models.items():
        rows = []
        correct_count = 0
        eval_count = 0
        exp_count = 0

        for file_name, true_label, X in samples:
            probs_dict, pred_label = predict_all_probs(model, X, id_to_label)

            if true_label.lower() == "experimental":
                result_mark = "-"
                exp_count += 1
            else:
                eval_count += 1
                is_correct = pred_label == true_label
                if is_correct:
                    correct_count += 1
                result_mark = "O" if is_correct else "X"

            row = {
                "파일명": file_name,
                "실제": true_label,
                "예측": pred_label,
                "결과": result_mark,
            }
            for cls in class_names:
                row[f"{cls}(%)"] = f"{probs_dict[cls] * 100:.1f}%"
            rows.append(row)

        df = pd.DataFrame(rows)
        acc = (correct_count / eval_count) * 100 if eval_count else 0.0
        exp_note = f"  |  experimental {exp_count}개 제외" if exp_count else ""

        print("\n" + "=" * 80)
        print(f"모델: {model_name}  |  정확도: {correct_count}/{eval_count} ({acc:.1f}%){exp_note}")
        print("=" * 80)
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()