# scripts/extract_local_keypoints.py

import os
import glob
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 입력 영상 폴더 (학습 / 테스트 분리)
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")

# 출력 키포인트(.npz) 폴더
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
TEST_KEYPOINT_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(TEST_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)
os.makedirs(TEST_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


def extract_3d_keypoints(
    video_path,
    dir_path=RAW_KEYPOINT_DIR,
    name="Data",
    overwrite=False,  # True이면 기존 npz 파일이 있어도 덮어쓰기
):
    # 출력 대상 폴더가 없으면 자동 생성
    os.makedirs(dir_path, exist_ok=True)
    out_path = os.path.join(dir_path, f"{name}.npz")

    # ✅ 이미 유효한 키포인트 파일이 존재하면 건너뜀
    if not overwrite and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f"⏭️ 이미 존재함 (건너뜀) → {out_path}")
        return

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(
        total=total_frames,
        desc=f"Extracting {name}",
        ascii=True,
        dynamic_ncols=False,
        disable=False,
    )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    if not pose_rows:
        print(f"⚠️ 키포인트 감지 실패 (건너뜀) → {video_path}")
        return

    df = pd.DataFrame(pose_rows)
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints ({len(df) // 33} frames) → {out_path}")


def process_folder(video_dir, out_dir, overwrite=False):
    # 하위 클래스 폴더들까지 재귀적으로 탐색하여 .mp4 파일만 수집
    video_paths = sorted(
        glob.glob(os.path.join(video_dir, "**", "*.mp4"), recursive=True)
    )
    print(f"\n📂 {video_dir} 에서 {len(video_paths)}개 영상 발견")

    for video_path in video_paths:
        # video_dir 기준 상대 경로의 폴더명 추출 (예: "circle", "rotation")
        rel_dir = os.path.relpath(os.path.dirname(video_path), video_dir)

        # 루트 바로 아래에 파일이 있으면 out_dir, 클래스 폴더 아래면 out_dir/클래스명
        target_out_dir = out_dir if rel_dir == "." else os.path.join(out_dir, rel_dir)
        os.makedirs(target_out_dir, exist_ok=True)

        name = os.path.splitext(os.path.basename(video_path))[0]
        extract_3d_keypoints(video_path, target_out_dir, name, overwrite=overwrite)


def main():
    process_folder(RAW_VIDEO_DIR, RAW_KEYPOINT_DIR)
    process_folder(TEST_VIDEO_DIR, TEST_KEYPOINT_DIR)

    # 덮어쓰기로 불러오고 싶을 때 (사용시 위 코드는 주석 처리)
    # process_folder(RAW_VIDEO_DIR, RAW_KEYPOINT_DIR, overwrite=True)
    # process_folder(TEST_VIDEO_DIR, TEST_KEYPOINT_DIR, overwrite=True)  


if __name__ == "__main__":
    main()