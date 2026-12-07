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


def build_confusion_matrix_html(true_labels, pred_labels, class_names):
    if not true_labels:
        return "<p class='cm-note'>평가 가능한 샘플이 없어 혼동 행렬을 표시할 수 없습니다.</p>"

    row_labels = list(class_names) + [
        lbl for lbl in sorted(set(true_labels)) if lbl not in class_names
    ]
    col_labels = list(class_names)
    counts = {(r, c): 0 for r in row_labels for c in col_labels}
    for t, p in zip(true_labels, pred_labels):
        if (t, p) in counts:
            counts[(t, p)] += 1

    header_cells = (
        "<th>실제 \\ 예측</th>"
        + "".join(f"<th>{c}</th>" for c in col_labels)
        + "<th class='cm-sum'>합계</th>"
        + "<th class='cm-sum'>재현율</th>"
    )

    body_rows = []
    for r in row_labels:
        row_total = sum(counts[(r, c)] for c in col_labels)
        cells = [f"<th>{r}</th>"]
        for c in col_labels:
            val = counts[(r, c)]
            if r == c:
                cls = "cm-diag" if val > 0 else "cm-zero"
            else:
                cls = "cm-err" if val > 0 else "cm-zero"
            cells.append(f"<td class='{cls}'>{val}</td>")

        recall_str = (
            f"{(counts[(r, r)] / row_total) * 100:.1f}%"
            if (r in col_labels and row_total > 0)
            else "-"
        )
        cells.append(f"<td class='cm-sum'>{row_total}</td>")
        cells.append(f"<td class='cm-sum'>{recall_str}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    col_totals = [sum(counts[(r, c)] for r in row_labels) for c in col_labels]
    grand_total = sum(col_totals)
    correct_total = sum(counts[(c, c)] for c in col_labels if c in row_labels)
    overall_acc = f"{(correct_total / grand_total) * 100:.1f}%" if grand_total else "-"

    total_row_cells = (
        ["<th class='cm-sum'>합계</th>"]
        + [f"<td class='cm-sum'>{tot}</td>" for tot in col_totals]
        + [f"<td class='cm-sum'>{grand_total}</td>", "<td class='cm-sum'>-</td>"]
    )
    body_rows.append(f"<tr>{''.join(total_row_cells)}</tr>")

    precision_cells = ["<th class='cm-sum'>정밀도</th>"]
    for c, col_tot in zip(col_labels, col_totals):
        prec_str = (
            f"{(counts[(c, c)] / col_tot) * 100:.1f}%"
            if (c in row_labels and col_tot > 0)
            else "-"
        )
        precision_cells.append(f"<td class='cm-sum'>{prec_str}</td>")
    precision_cells.append("<td class='cm-sum'>-</td>")
    precision_cells.append(f"<td class='cm-sum'>{overall_acc}</td>")
    body_rows.append(f"<tr>{''.join(precision_cells)}</tr>")

    return f"""
        <table class="cm-table">
            <thead><tr>{header_cells}</tr></thead>
            <tbody>{''.join(body_rows)}</tbody>
        </table>
    """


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
    cm_cards = []
    detail_sections = []
    exp_note_global = ""

    for model_name, model in models.items():
        rows = []
        eval_true_labels = []
        eval_pred_labels = []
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
                eval_true_labels.append(true_label)
                eval_pred_labels.append(pred_label)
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
        if exp_count and not exp_note_global:
            exp_note_global = f"<span class='cm-note'>(experimental {exp_count}개 제외)</span>"

        # 터미널에는 요약 1줄만 출력
        print(f"[{model_name}] 정확도: {correct_count}/{eval_count} ({acc:.1f}%){exp_note}")

        # 상단 혼동 행렬 카드 생성
        cm_html = build_confusion_matrix_html(eval_true_labels, eval_pred_labels, class_names)
        cm_cards.append(f"""
        <div class="cm-card">
            <div class="cm-card-title">
                <a href="#model-{model_name}">{model_name}</a>
                <span class="badge">{correct_count}/{eval_count} ({acc:.1f}%)</span>
            </div>
            {cm_html}
        </div>
        """)

        # 하단 세부 예측 결과 표 생성 (X는 빨간색, -는 회색 강조)
        headers = "".join(f"<th>{col}</th>" for col in df.columns)
        body_rows = []
        for _, r in df.iterrows():
            res = r["결과"]
            row_cls = "wrong" if res == "X" else ("exp" if res == "-" else "")
            cells = "".join(f"<td>{r[col]}</td>" for col in df.columns)
            body_rows.append(f"<tr class='{row_cls}'>{cells}</tr>")

        detail_sections.append(f"""
        <h2 id="model-{model_name}">모델: {model_name}
            <span class="badge">정확도: {correct_count}/{eval_count} ({acc:.1f}%){exp_note}</span>
        </h2>
        <table class="result-table">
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
    h1 {{ margin-top: 0; }}
    h2 {{ margin-top: 32px; font-size: 18px; }}
    .section-title {{ margin: 20px 0 12px; font-size: 18px; }}
    .badge {{ font-size: 13px; font-weight: normal; color: #555; margin-left: 8px; }}
    .cm-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; margin-bottom: 32px; }}
    @media (max-width: 1100px) {{ .cm-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    @media (max-width: 720px) {{ .cm-grid {{ grid-template-columns: 1fr; }} }}
    .cm-card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); overflow-x: auto; }}
    .cm-card-title {{ display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 10px; font-size: 15px; font-weight: 700; }}
    .cm-card-title a {{ color: #111827; text-decoration: none; }}
    .cm-card-title a:hover {{ text-decoration: underline; }}
    table {{ border-collapse: collapse; background: #fff; font-size: 13px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
    table.result-table {{ width: 100%; }}
    table.cm-table {{ width: 100%; box-shadow: none; font-size: 12px; }}
    th, td {{ border: 1px solid #e5e7eb; padding: 7px 10px; text-align: center; }}
    table.cm-table th, table.cm-table td {{ padding: 6px 8px; white-space: nowrap; }}
    th {{ background: #f3f4f6; font-weight: 600; }}
    table.result-table td:first-child {{ text-align: left; font-family: monospace; }}
    tr.wrong {{ background: #fef2f2; color: #dc2626; font-weight: bold; }}
    tr.exp {{ background: #f9fafb; color: #6b7280; }}
    td.cm-diag {{ background: #ecfdf5; color: #047857; font-weight: bold; }}
    td.cm-err {{ background: #fef2f2; color: #dc2626; font-weight: bold; }}
    td.cm-zero {{ color: #9ca3af; }}
    td.cm-sum, th.cm-sum {{ background: #f9fafb; font-weight: 600; color: #374151; }}
    .cm-note {{ font-size: 12px; font-weight: normal; color: #6b7280; margin-left: 6px; }}
    hr.divider {{ border: 0; border-top: 1px solid #e5e7eb; margin: 28px 0 8px; }}
    </style>
    </head>
    <body>
    <h1>테스트셋 모델별 평가 결과</h1>
    <h2 class="section-title">혼동 행렬 요약 {exp_note_global}</h2>
    <div class="cm-grid">
        {''.join(cm_cards)}
    </div>
    <hr class="divider">
    {''.join(detail_sections)}
    </body>
    </html>"""

    html_path = out_dir / "predict_table.html"
    html_path.write_text(html_doc, encoding="utf-8")
    print(f"\n결과 표 저장 완료: {html_path}")
    webbrowser.open(html_path.resolve().as_uri())


if __name__ == "__main__":
    main()