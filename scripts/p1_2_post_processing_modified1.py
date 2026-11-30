import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)

# ============================================================
# 2. 제공된 후처리 (비교 기준): 프레임마다 발을 바닥에 붙임
# ============================================================
def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """
    seq = raw_seq.copy()

    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 프레임마다 두 발끝 중 낮은 쪽 → 그 프레임의 바닥
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    frame_ground = foot_y[:, None]

    seq[:, :, 1] -= frame_ground
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq

# -------------------------------------------------------
# 3-1. 원인 1 해결방법 : 발바닥이 바닥보다 높으면 높은 그대로 남게 함
# -------------------------------------------------------
def create_global_ground_target(raw_seq):
    """
    raw_seq: (T,33,3)
    """
    seq = raw_seq.copy()

    # [수정 1] 발끝(31, 32)뿐 아니라 뒤꿈치(29, 30)도 바닥 기준에 포함
    FOOT_JOINTS = [29, 30, 31, 32]

    # 프레임마다 발에서 가장 낮은 높이 구하기
    lowest_foot = seq[:, FOOT_JOINTS, 1].min(axis=1)    

    # [수정 2] 프레임마다가 아니라 영상 전체에서 바닥 높이를 하나로 고정
    # 프레임마다 구한 '발에서 가장 낮은 높이'를 낮은 순서로 줄 세웠을 때,
    # 최솟값이 아닌 하위 10% 지점의 값을 바닥으로 설정 (좌표가 튄 프레임의 영향을 줄이기 위해) 
    ground = np.percentile(lowest_foot, 10)             

    # 모든 프레임에서 같은 값을 뺌 → 바닥이 고정됨
    seq[:, :, 1] -= ground

    # [수정 3] 0 아래 값을 0으로 끌어올리는 clamp는 하지 않음
    return seq


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # -------------------------------------------------------
        # 원인 1 해결방법 : 발바닥이 바닥보다 높으면 높은 그대로 남게 함
        # -------------------------------------------------------
        global_seq = create_global_ground_target(raw_seq)
        global_out_path = os.path.join(OUT_DIR, f"{base}_improved1.npy")
        np.save(global_out_path, global_seq)
        print(f"Saved improved1 → {global_out_path}")
        export_unity_csv(global_seq, os.path.join(OUT_DIR, f"{base}_improved1.csv"))

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    vis = PoseViser(fps=15)
    raw = np.load(os.path.join(OUT_DIR, f"{base}_improved1.npy"))
    print(raw.shape)
    vis.play_sequence(raw[::4])


if __name__ == "__main__":
    main()