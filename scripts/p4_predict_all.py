from pathlib import Path
import sys
import json
from importlib import import_module

import numpy as np
import pandas as pd
import torch

import webbrowser

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ActionMLP = import_module("p3_train_mlp").ActionMLP
ActionCNN = import_module("p3_train_cnn").ActionCNN
ActionRNN = import_module("p3_train_rnn").ActionRNN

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
    if "cnn" in name:
        return ActionCNN(num_classes=num_classes)
    if "rnn" in name:
        return ActionRNN(num_classes=num_classes)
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

    # 3. 모델별 전체 테스트 결과 표 생성 (HTML 저장 후 브라우저 자동 실행)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    html_sections = []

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
        exp_note = f" | experimental {exp_count}개 제외" if exp_count else ""

        # 터미널에는 요약 1줄만 출력
        print(f"[{model_name}] 정확도: {correct_count}/{eval_count} ({acc:.1f}%){exp_note}")

        # HTML 표 생성 (X는 빨간색, -는 회색 강조)
        headers = "".join(f"<th>{col}</th>" for col in df.columns)
        body_rows = []
        for _, r in df.iterrows():
            res = r["결과"]
            row_cls = "wrong" if res == "X" else ("exp" if res == "-" else "")
            cells = "".join(f"<td>{r[col]}</td>" for col in df.columns)
            body_rows.append(f"<tr class='{row_cls}'>{cells}</tr>")

        html_sections.append(f"""
        <h2>모델: {model_name}
            <span class="badge">정확도: {correct_count}/{eval_count} ({acc:.1f}%){exp_note}</span>
        </h2>
        <table>
            <thead><tr>{headers}</tr></thead>
            <tbody>{''.join(body_rows)}</tbody>
        </table>
        """)

    html_doc = f"""<!DOCTYPE html>
    <html lang="ko">
    <head>
    <meta charset="UTF-8">
    <title>모델 평가 결과</title>
    <style>
    body {{ font-family: 'Malgun Gothic', sans-serif; padding: 24px; background: #fafafa; color: #222; }}
    h2 {{ margin-top: 32px; font-size: 18px; }}
    .badge {{ font-size: 13px; font-weight: normal; color: #555; margin-left: 8px; }}
    table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 13px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
    th, td {{ border: 1px solid #e5e7eb; padding: 7px 10px; text-align: center; }}
    th {{ background: #f3f4f6; font-weight: 600; }}
    td:first-child {{ text-align: left; font-family: monospace; }}
    tr.wrong {{ background: #fef2f2; color: #dc2626; font-weight: bold; }}
    tr.exp {{ background: #f9fafb; color: #6b7280; }}
    </style>
    </head>
    <body>
    <h1>테스트셋 모델별 평가 결과</h1>
    {''.join(html_sections)}
    </body>
    </html>"""

    html_path = out_dir / "predict_table.html"
    html_path.write_text(html_doc, encoding="utf-8")
    print(f"\n결과 표 저장 완료: {html_path}")
    webbrowser.open(html_path.resolve().as_uri())


if __name__ == "__main__":
    main()