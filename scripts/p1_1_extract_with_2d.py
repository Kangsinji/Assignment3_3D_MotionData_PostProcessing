"""
p1_1_extract_with_2d.py
이미 받아둔 영상(data/raw_videos/*.mp4)에서 BlazePose 키포인트를 다시 추출한다.
기존 p1_create_raw_keypoints.py와 다른 점:
  - 3D world 좌표(data)에 더해 화면 기준 2D 좌표(image)도 함께 저장한다.
    → world 좌표는 골반이 항상 원점이라 몸 전체의 위치(점프, 좌우 이동)가 없다.
       2D 좌표에는 골반이 화면 어디에 있는지가 남아 있어서 이걸로 복원한다.
  - 영상 fps와 해상도도 함께 저장한다.
  - 'data' 배열 형식은 기존과 똑같아서 p2_create_dataset.py 등은 그대로 쓸 수 있다.

사용법 (프로젝트 폴더에서)
  python scripts/p1_1_extract_with_2d.py --name 영상이름
"""

import os
import argparse
from glob import glob, escape

import cv2
import numpy as np
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")


def find_existing_npz(name):
    """기존 npz가 하위 폴더(클래스 폴더)에 있으면 같은 위치에 덮어쓰기 위해 찾는다."""
    found = glob(os.path.join(escape(RAW_KEYPOINT_DIR), "**", escape(f"{name}.npz")), recursive=True)
    return found[0] if found else os.path.join(RAW_KEYPOINT_DIR, f"{name}.npz")


def extract_world_and_image(video_path, out_path):
    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"영상: fps={fps:.1f}, {W}x{H}, {total}프레임")

    world_rows, image_rows = [], []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks and res.pose_landmarks:
            for i, (lw, li) in enumerate(zip(res.pose_world_landmarks.landmark,
                                             res.pose_landmarks.landmark)):
                # 3D world 좌표: 기존과 동일
                world_rows.append([frame_idx, i, lw.x, -lw.y, lw.z, lw.visibility])
                # 2D 화면 좌표: 0~1 값을 픽셀 단위로 변환
                image_rows.append([frame_idx, i, li.x * W, li.y * H, li.visibility])

        frame_idx += 1
        if frame_idx % 1000 == 0:
            print(f"  {frame_idx}/{total} 프레임 처리")

    cap.release()
    pose.close()

    np.savez(
        out_path,
        data=np.array(world_rows, dtype=float),    # (N, 6) frame, landmark, x, y, z, visibility
        image=np.array(image_rows, dtype=float),   # (N, 5) frame, landmark, u, v, visibility
        fps=fps,
        size=np.array([W, H]),
    )
    detected = len(world_rows) // 33
    print(f"인식 성공 {detected} / 전체 {frame_idx}프레임")
    print(f"저장 → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="영상 이름 (확장자 제외)")
    args = parser.parse_args()

    video_path = os.path.join(RAW_VIDEO_DIR, f"{args.name}.mp4")
    if not os.path.exists(video_path):
        raise FileNotFoundError(video_path)

    out_path = find_existing_npz(args.name)
    extract_world_and_image(video_path, out_path)


if __name__ == "__main__":
    main()
