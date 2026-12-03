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


def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(
        total=total_frames,
        desc=f"Extracting {name}",
        ascii=True,
        dynamic_ncols=False,
        disable=False,  # 진행률 바 표시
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
    out_path = os.path.join(dir_path, f"{name}.npz")
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints ({len(df) // 33} frames) → {out_path}")


def process_folder(video_dir, out_dir):
    video_paths = sorted(glob.glob(os.path.join(video_dir, "*.mp4")))
    print(f"\n📂 {video_dir} 에서 {len(video_paths)}개 영상 발견")

    for video_path in video_paths:
        # 확장자(.mp4) 제외한 순수 파일명을 name으로 사용
        name = os.path.splitext(os.path.basename(video_path))[0]
        extract_3d_keypoints(video_path, out_dir, name)


def main():
    process_folder(RAW_VIDEO_DIR, RAW_KEYPOINT_DIR)
    process_folder(TEST_VIDEO_DIR, TEST_KEYPOINT_DIR)


if __name__ == "__main__":
    main()