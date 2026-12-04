from pathlib import Path
import sys
import json
import time
import threading
from importlib import import_module

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from utils.viser_test import PoseViser

ActionMLP = import_module("p3_train_mlp").ActionMLP
ActionCNN = import_module("p3_train_cnn").ActionCNN
ActionRNN = import_module("p3_train_rnn").ActionRNN

MODEL_DIR = ROOT / "checkpoints"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_DIR = ROOT / "data" / "test_keypoints"

SEQ_LENGTH = 30
STRIDE = 15
EMPTY_OPTION = "-"
MODEL_COLORS = ["#2563eb", "#f97316", "#10b981"]  # 최대 3개 모델 선 색상 (파랑, 주황, 초록)


def create_model_from_filename(stem_name, num_classes):
    """체크포인트 파일명 키워드에 따라 알맞은 모델 구조를 생성"""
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


def compute_realtime_probs(model, motion, device):
    """stride=1로 매 프레임 시점의 최근 30프레임 확률을 미리 계산"""
    windows = np.array(
        [
            motion[start:start + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
            for start in range(len(motion) - SEQ_LENGTH + 1)
        ],
        dtype=np.float32,
    )
    X = torch.from_numpy(windows).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(X), dim=1).cpu().numpy()

    return [None] * (SEQ_LENGTH - 1) + [p for p in probs]


def build_svg_polylines(model_frame_probs, true_idx, total_frames):
    """영상 로드 시 1회만 모델별 정답 확률 SVG polyline 좌표 문자열을 미리 생성"""
    width, height = 260, 130
    pad_l, pad_r, pad_t, pad_b = 32, 10, 10, 20
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    denom = max(1, total_frames - 1)

    polylines = {}
    for model_name, frame_probs in model_frame_probs.items():
        pts = []
        for t, probs in enumerate(frame_probs):
            if probs is None:
                continue
            x = pad_l + (t / denom) * plot_w
            y = pad_t + (1.0 - float(probs[true_idx])) * plot_h
            pts.append(f"{x:.1f},{y:.1f}")
        polylines[model_name] = " ".join(pts)
    return polylines


def render_true_prob_chart(
    frame_idx, total_frames, true_label, true_idx, model_frame_probs, svg_polylines
):
    """정답 라벨 예측 확률 추이 꺾은선그래프(SVG) HTML 생성"""
    if true_idx is None:
        return (
            "<div style='margin-top: 10px; padding-top: 8px; border-top: 1px solid #666; "
            "color: #888; font-size: 12px;'>"
            f"미학습 라벨({true_label})은 정답 확률 그래프를 표시하지 않습니다."
            "</div>"
        )

    width, height = 260, 130
    pad_l, pad_r, pad_t, pad_b = 32, 10, 10, 20
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    denom = max(1, total_frames - 1)

    cur_x = pad_l + (frame_idx / denom) * plot_w

    legend_items = []
    for idx, model_name in enumerate(model_frame_probs.keys()):
        color = MODEL_COLORS[idx % len(MODEL_COLORS)]
        legend_items.append(
            f"<span style='margin-right: 8px; white-space: nowrap;'>"
            f"<span style='display: inline-block; width: 10px; height: 3px; "
            f"background: {color}; vertical-align: middle; margin-right: 4px;'></span>"
            f"{model_name}</span>"
        )

    svg_parts = [
        f"<svg viewBox='0 0 {width} {height}' style='width: 100%; height: auto; display: block; margin-top: 4px;'>",
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l + plot_w}' y2='{pad_t}' stroke='#e5e7eb' stroke-width='1'/>",
        f"<line x1='{pad_l}' y1='{pad_t + plot_h / 2:.1f}' x2='{pad_l + plot_w}' y2='{pad_t + plot_h / 2:.1f}' "
        "stroke='#d1d5db' stroke-width='1' stroke-dasharray='3,3'/>",
        f"<line x1='{pad_l}' y1='{pad_t + plot_h}' x2='{pad_l + plot_w}' y2='{pad_t + plot_h}' stroke='#9ca3af' stroke-width='1'/>",
        f"<text x='{pad_l - 4}' y='{pad_t + 3}' font-size='9' text-anchor='end' fill='#666'>100%</text>",
        f"<text x='{pad_l - 4}' y='{pad_t + plot_h / 2 + 3:.1f}' font-size='9' text-anchor='end' fill='#666'>50%</text>",
        f"<text x='{pad_l - 4}' y='{pad_t + plot_h + 3}' font-size='9' text-anchor='end' fill='#666'>0%</text>",
        f"<text x='{pad_l}' y='{height - 4}' font-size='9' text-anchor='start' fill='#666'>1</text>",
        f"<text x='{pad_l + plot_w}' y='{height - 4}' font-size='9' text-anchor='end' fill='#666'>{total_frames}f</text>",
    ]

    for idx, (model_name, _) in enumerate(model_frame_probs.items()):
        color = MODEL_COLORS[idx % len(MODEL_COLORS)]
        pts = svg_polylines.get(model_name, "")
        if pts:
            svg_parts.append(
                f"<polyline fill='none' stroke='{color}' stroke-width='1.8' points='{pts}'/>"
            )

    svg_parts.append(
        f"<line x1='{cur_x:.1f}' y1='{pad_t}' x2='{cur_x:.1f}' y2='{pad_t + plot_h}' "
        "stroke='#111827' stroke-width='1' stroke-dasharray='2,2'/>"
    )

    for idx, (_, frame_probs) in enumerate(model_frame_probs.items()):
        probs = frame_probs[frame_idx]
        if probs is None:
            continue
        color = MODEL_COLORS[idx % len(MODEL_COLORS)]
        cur_y = pad_t + (1.0 - float(probs[true_idx])) * plot_h
        svg_parts.append(
            f"<circle cx='{cur_x:.1f}' cy='{cur_y:.1f}' r='3' fill='{color}' stroke='#fff' stroke-width='1'/>"
        )

    svg_parts.append("</svg>")

    return (
        "<div style='margin-top: 10px; padding-top: 8px; border-top: 1px solid #666;'>"
        f"<div style='font-size: 12px; font-weight: bold; margin-bottom: 4px;'>"
        f"정답({true_label}) 예측 확률 추이</div>"
        f"<div style='font-size: 11px; line-height: 1.4;'>{''.join(legend_items)}</div>"
        f"{''.join(svg_parts)}"
        "</div>"
    )


def render_probs_html(
    frame_idx,
    total_frames,
    true_label,
    true_idx,
    model_frame_probs,
    model_avg_probs,
    svg_polylines,
    class_names,
):
    """모델별 현재 프레임 확률(괄호: 전체 평균) + 정답 확률 추이 꺾은선그래프 HTML 렌더링"""
    parts = [
        "<div style='font-family: monospace; font-size: 13px; line-height: 1.6;'>",
        f"<div style='margin-bottom: 6px;'><b>Frame:</b> {frame_idx + 1} / {total_frames}</div>",
    ]

    for model_name, frame_probs in model_frame_probs.items():
        avg_dict = model_avg_probs.get(model_name, {})
        parts.append(
            "<div style='margin-top: 8px; padding-top: 6px; border-top: 1px solid #666;'>"
            f"<b>[{model_name}]</b> "
            "<span style='color: #6b7280; font-size: 11px;'>실시간 (전체평균)</span>"
            "</div>"
        )
        probs = frame_probs[frame_idx]
        top_idx = int(np.argmax(probs)) if probs is not None else -1
        avg_values = [avg_dict.get(cls, 0.0) for cls in class_names]
        avg_top_idx = int(np.argmax(avg_values)) if avg_dict else -1

        for i, cls in enumerate(class_names):
            avg_pct = avg_values[i] * 100.0

            # 실시간 표시 문자열 및 최고 확률 색상
            if probs is None:
                realtime_str = "..."
                style = ""
            else:
                realtime_str = f"{probs[i] * 100.0:5.1f}%"
                if i == top_idx:
                    if true_idx is None:
                        style = "color: #2563eb; font-weight: bold;"  # 미학습: 파랑
                    elif top_idx == true_idx:
                        style = "color: #16a34a; font-weight: bold;"  # 정답: 초록
                    else:
                        style = "color: #ff4d4f; font-weight: bold;"  # 오답: 빨강
                else:
                    style = ""

            # 전체 평균 최고 확률 색상
            if i == avg_top_idx:
                if true_idx is None:
                    avg_style = "color: #2563eb; font-weight: bold;"  # 미학습: 파랑
                elif avg_top_idx == true_idx:
                    avg_style = "color: #16a34a; font-weight: bold;"  # 정답: 초록
                else:
                    avg_style = "color: #ff4d4f; font-weight: bold;"  # 오답: 빨강
            else:
                avg_style = "color: #6b7280; font-weight: normal;"

            parts.append(
                f"<div style='{style}'>{cls}: {realtime_str} "
                f"<span style='{avg_style}'>({avg_pct:5.1f}%)</span>"
                "</div>"
            )

    parts.append(
        render_true_prob_chart(
            frame_idx, total_frames, true_label, true_idx, model_frame_probs, svg_polylines
        )
    )
    parts.append("</div>")
    return "".join(parts)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}
    class_names = [id_to_label[i] for i in range(len(id_to_label))]
    num_classes = len(class_names)

    # 1. 체크포인트 최대 3개 로드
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

    file_map = {
        path.relative_to(TEST_DIR).as_posix(): path
        for path in test_files
    }
    file_options = [EMPTY_OPTION] + list(file_map.keys())

    # 2. Viser GUI 패널 초기화 (기본값 빈 상태)
    vis = PoseViser(fps=30)
    gui_file = vis.server.gui.add_dropdown(
        "File",
        options=file_options,
        initial_value=EMPTY_OPTION,
    )
    gui_true = vis.server.gui.add_text("True Label", initial_value="-", disabled=True)
    gui_probs_panel = vis.server.gui.add_html(
        "<div style='color: #888;'>File 드롭다운에서 영상을 선택하세요.</div>"
    )

    state_lock = threading.Lock()
    state = {
        "motion": None,
        "true_label": "-",
        "true_idx": None,
        "model_frame_probs": None,
        "model_avg_probs": None,
        "svg_polylines": None,
        "frame_idx": 0,
    }

    def load_video(file_key):
        if file_key == EMPTY_OPTION:
            with state_lock:
                state["motion"] = None
                state["true_label"] = "-"
                state["true_idx"] = None
                state["model_frame_probs"] = None
                state["model_avg_probs"] = None
                state["svg_polylines"] = None
                state["frame_idx"] = 0
            gui_true.value = "-"
            gui_probs_panel.content = (
                "<div style='color: #888;'>File 드롭다운에서 영상을 선택하세요.</div>"
            )
            return

        selected_path = file_map[file_key]
        true_label = selected_path.parent.name
        true_idx = labels.get(true_label, None)
        gui_true.value = true_label

        try:
            motion = load_raw_keypoints(selected_path)
            sequences = create_sequences(motion)
        except ValueError as e:
            with state_lock:
                state["motion"] = None
                state["model_frame_probs"] = None
                state["model_avg_probs"] = None
                state["svg_polylines"] = None
                state["frame_idx"] = 0
            gui_probs_panel.content = f"<div style='color: #ff4d4f;'>[건너뜀] {e}</div>"
            print(f"\n[건너뜀] {file_key}: {e}")
            return

        X = torch.from_numpy(sequences).to(device)
        print(f"\n파일: {file_key} (정답: {true_label})")

        model_frame_probs = {}
        model_avg_probs = {}
        for name, model in models.items():
            probs_dict, _ = predict_all_probs(model, X, id_to_label)
            sorted_items = sorted(
                probs_dict.items(), key=lambda item: item[1], reverse=True
            )
            prob_str = " | ".join(
                f"{cls}: {prob * 100:.1f}%" for cls, prob in sorted_items
            )
            print(f"  - [{name}] (전체 평균) {prob_str}")
            model_frame_probs[name] = compute_realtime_probs(model, motion, device)
            model_avg_probs[name] = probs_dict

        svg_polylines = (
            build_svg_polylines(model_frame_probs, true_idx, len(motion))
            if true_idx is not None
            else {}
        )

        with state_lock:
            state["motion"] = motion
            state["true_label"] = true_label
            state["true_idx"] = true_idx
            state["model_frame_probs"] = model_frame_probs
            state["model_avg_probs"] = model_avg_probs
            state["svg_polylines"] = svg_polylines
            state["frame_idx"] = 0

    @gui_file.on_update
    def _(_):
        load_video(gui_file.value)

    print("\n브라우저에서 File 드롭다운을 클릭해 영상을 선택하세요. (종료: Ctrl + C)")

    try:
        while True:
            with state_lock:
                motion = state["motion"]
                true_label = state["true_label"]
                true_idx = state["true_idx"]
                model_frame_probs = state["model_frame_probs"]
                model_avg_probs = state["model_avg_probs"]
                svg_polylines = state["svg_polylines"]
                idx = state["frame_idx"]
                if motion is not None:
                    state["frame_idx"] = (idx + 1) % len(motion)

            if motion is not None:
                vis._update_frame(motion[idx])
                gui_probs_panel.content = render_probs_html(
                    idx,
                    len(motion),
                    true_label,
                    true_idx,
                    model_frame_probs,
                    model_avg_probs,
                    svg_polylines,
                    class_names,
                )

            time.sleep(1.0 / vis.fps)
    except KeyboardInterrupt:
        print("\n🛑 종료합니다.")


if __name__ == "__main__":
    main()