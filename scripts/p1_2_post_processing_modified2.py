import os, sys
from glob import glob, escape

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)

# Viser로 바로 재생할지 여부 (정확한 비교는 p1_3_compare_video.py 사용 권장)
SHOW_VISER = False

# 점프 평가에 쓸 시간(초): 원본 영상에서 확인한 6번 점프의 최고점과 그 직전 착지 순간
JUMP_PEAKS    = [50.60, 51.50, 52.37, 53.27, 54.20, 55.00]
JUMP_LANDINGS = [50.20, 51.10, 52.00, 52.90, 53.80, 54.60]
# 각 순간 앞뒤로 몇 프레임까지 볼지 (60fps 기준 4프레임 ≈ 0.07초)
JUMP_WINDOW = 4

# BlazePose 관절 번호
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
FOOT_JOINTS = [29, 30, 31, 32]   # 왼/오른 뒤꿈치, 왼/오른 발끝


# ============================================================
# 1. 데이터 불러오기
# ============================================================
def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values.astype(float)  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def load_image_keypoints(npz_path):
    """
    p1_1_extract_with_2d.py로 추출한 npz에서 2D 화면 좌표(T,33,2)와 fps를 읽는다.
    예전 방식으로 추출한 npz라 2D 좌표가 없으면 (None, 기본 fps)를 돌려준다.
    """
    npz = np.load(npz_path, allow_pickle=True)
    if "image" not in npz.files:
        return None, 30.0

    img = npz["image"]
    df = pd.DataFrame(img, columns=["frame", "landmark", "u", "v", "visibility"])
    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts_seq.append(group[["u", "v"]].values.astype(float))  # (33,2)

    return np.array(pts_seq), float(npz["fps"])


def load_video_frames(npz_path):
    """
    npz에 저장된 '원본 영상의 프레임 번호'(인식에 성공한 프레임만, 오름차순)를 돌려준다.
    _raw/_target/_improved 배열의 i번째 = 영상의 video_frames[i]번째 프레임
    (인식 실패 프레임이 빠져 있어서 배열 번호와 영상 프레임 번호가 다를 수 있음)
    """
    data = np.load(npz_path, allow_pickle=True)["data"]
    return np.unique(data[:, 0].astype(int))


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


# ============================================================
# 3-1. 원인 1 해결방법: 원인 1(프레임마다 바닥 맞춤)을 고친 후처리 (world 좌표만 사용)
# ============================================================
def create_global_ground_target(raw_seq):
    """
    제공된 후처리 방법과 달리
      - 바닥 높이를 프레임마다가 아니라 영상 전체에서 한 번만 정한다.
      - 바닥 기준에 발끝(31, 32)뿐 아니라 뒤꿈치(29, 30)도 포함한다.
      - 0 아래 값을 0으로 눌러 올리는 clamp를 하지 않는다. (다리 모양이 찌그러지지 않게)
    원인 1만 해결한 상태라서, 원인 2(골반이 원점에 고정)가 남아 있으면 점프는 여전히 거의 안 보일 것이다.
    → 결과를 보고 더 근본적인 원인 2를 찾아가는 실험
    """
    seq = raw_seq.copy()
    lowest_foot = seq[:, FOOT_JOINTS, 1].min(axis=1)
    ground = np.percentile(lowest_foot, 10)
    seq[:, :, 1] -= ground
    return seq


# ============================================================
# 3-2. 원인 2 해결방법: 원인 1 해결방법 + 2D 골반 이동으로 몸 전체의 위치(루트)를 복원
# ============================================================
def moving_average(x, win):
    """양 끝을 늘려서 이동평균 (길이 유지)."""
    if win <= 1:
        return x
    pad = win // 2
    xp = np.pad(x, (pad, win - 1 - pad), mode="edge")
    return np.convolve(xp, np.ones(win) / win, mode="valid")


def create_root_restored_target(raw_seq, img_seq, fps, fix_floor=True):
    """
    raw_seq: (T,33,3) world 좌표 (골반이 항상 원점)
    img_seq: (T,33,2) 2D 화면 좌표 (픽셀, v는 아래쪽이 +)
    return:  (T,33,3) 몸 전체의 상하 이동(점프)을 되살린 좌표

    단계
      ① 2D에서 골반 중심이 화면에서 위아래로 얼마나 움직였는지(픽셀) 구한다.
      ② 몸통 길이(어깨 중심~골반 중심)를 3D(미터)와 2D(픽셀)에서 각각 재서
         '1픽셀 = 몇 미터'인지 비율을 구한다. (영상 전체에서 하나)
      ③ 픽셀 이동량 × 비율 = 미터 단위 이동량 → 모든 관절에 더한다.
      ④ 바닥 높이는 영상 전체에서 한 번만 정한다. (원인 1 해결 방법과 같음)
    """
    seq = raw_seq.copy()

    # ① 2D 골반 중심과 어깨 중심 (픽셀)
    hip_px = (img_seq[:, L_HIP] + img_seq[:, R_HIP]) / 2
    sh_px = (img_seq[:, L_SHOULDER] + img_seq[:, R_SHOULDER]) / 2

    # ② 몸통 길이로 '1픽셀 = 몇 미터' 비율 구하기 (영상 전체에서 중앙값 하나)
    hip_w = (raw_seq[:, L_HIP] + raw_seq[:, R_HIP]) / 2
    sh_w = (raw_seq[:, L_SHOULDER] + raw_seq[:, R_SHOULDER]) / 2
    torso_w = np.linalg.norm(sh_w - hip_w, axis=1)      # 3D 몸통 길이 (미터)
    torso_px = np.linalg.norm(sh_px - hip_px, axis=1)   # 2D 몸통 길이 (픽셀)
    scale = np.median(torso_w / np.maximum(torso_px, 1e-6))

    # ③ 골반이 평소 위치(영상 전체 중앙값)보다 올라간 만큼 → 미터로 바꿔 몸 전체에 더함
    root_y = -(hip_px[:, 1] - np.median(hip_px[:, 1])) * scale   # 화면 v는 아래가 + → 뒤집기

    # 2D 골반 좌표의 작은 떨림만 살짝 정리 (60fps 기준 5프레임 ≈ 0.08초)
    smooth_win = max(3, int(round(fps / 12)) | 1)
    root_y = moving_average(root_y, smooth_win)

    seq[:, :, 1] += root_y[:, None]

    # ④ 영상 전체 기준 바닥 하나 (뒤꿈치 포함)
    lowest_foot = seq[:, FOOT_JOINTS, 1].min(axis=1)
    ground = np.percentile(lowest_foot, 10)
    seq[:, :, 1] -= ground

    # ⑤ 바닥을 뚫은 프레임만 몸 전체를 바닥 위로 들어 올림
    # (관절 하나만 0으로 올리는 원래 clamp와 달리, 몸 전체를 같이 올려서 자세가 유지됨)
    # fix_floor=False면 ⑤를 건너뜀 → 보정 전후를 비교하기 위한 옵션
    if fix_floor:
        lowest_foot = seq[:, FOOT_JOINTS, 1].min(axis=1)
        seq[:, :, 1] -= np.minimum(lowest_foot, 0)[:, None]

    return seq


# ============================================================
# 4. 평가 지표
# ============================================================
def jump_metrics(seq, video_frames, fps):
    """
    seq:          (T,33,3) 평가할 결과
    video_frames: (T,)     seq의 각 프레임이 원본 영상의 몇 번째 프레임인지
    fps:          원본 영상 fps

    return: (요약 딕셔너리, 점프별 결과 리스트)
      - 최고점 발 높이: 각 점프 최고점 주변에서 '가장 낮은 발'이 가장 높이 올라간 값
      - 착지 발 높이:   각 착지 순간 주변에서 '가장 낮은 발'이 가장 낮게 내려간 값
      - 골반 높이 차이: 최고점의 골반 높이 - 착지 때의 골반 높이
      - 바닥 아래 프레임 수: 영상 전체에서 가장 낮은 발이 바닥보다 2cm 넘게 아래인 프레임 수
    """
    lowest_foot = seq[:, FOOT_JOINTS, 1].min(axis=1) * 100           # cm
    hip_y = (seq[:, L_HIP, 1] + seq[:, R_HIP, 1]) / 2 * 100           # cm

    def window(t):
        """시간(초) → 그 순간 앞뒤 JUMP_WINDOW 프레임에 해당하는 배열 번호들"""
        f = int(round(t * fps))                                       # 영상 프레임 번호
        idx = np.where(np.abs(video_frames - f) <= JUMP_WINDOW)[0]
        if len(idx) == 0:
            raise ValueError(f"{t}초 주변에 인식된 프레임이 없습니다.")
        return idx

    per_jump = []
    for n, (t_peak, t_land) in enumerate(zip(JUMP_PEAKS, JUMP_LANDINGS), start=1):
        p, l = window(t_peak), window(t_land)
        per_jump.append({
            "점프": n,
            "최고점 시간(초)": t_peak,
            "최고점 발 높이(cm)": round(lowest_foot[p].max(), 1),
            "착지 시간(초)": t_land,
            "착지 발 높이(cm)": round(lowest_foot[l].min(), 1),
            "골반 높이 차이(cm)": round(hip_y[p].max() - hip_y[l].min(), 1),
        })

    jumps = pd.DataFrame(per_jump)
    summary = {
        "최고점 평균 발 높이(cm)": round(jumps["최고점 발 높이(cm)"].mean(), 1),
        "착지 평균 발 높이(cm)": round(jumps["착지 발 높이(cm)"].mean(), 1),
        "최고점-착지 골반 높이 차이 평균(cm)": round(jumps["골반 높이 차이(cm)"].mean(), 1),
        "바닥 아래 프레임 수(-2cm)": int((lowest_foot < -2).sum()),
    }
    return summary, per_jump


# ============================================================
# 5. Unity용 CSV
# ============================================================
def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """
    T, n_landmarks, _ = motion.shape
    frames = np.repeat(np.arange(T), n_landmarks)
    landmarks = np.tile(np.arange(n_landmarks), T)
    flat = motion.reshape(-1, 3)

    df = pd.DataFrame({
        "frame": frames,
        "landmark": landmarks,
        "x": flat[:, 0],
        "y": flat[:, 1],
        "z": flat[:, 2],
        "visibility": 1.0,
    })
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Unity CSV saved: {output_path}  ({T} frames)")


# ============================================================
# main
# ============================================================
def main():
    paths = glob(os.path.join(escape(RAW_KEYPOINTS_DIR), "**", "*.npz"), recursive=True)
    print(f"Found {len(paths)} raw keypoint files")

    metric_rows = []
    jump_rows = []
    for path in paths:
        base = os.path.basename(path).replace(".npz", "")
        print(f"\n=== {base} ===")

        # 1) 원본
        raw_seq = load_raw_keypoints(path)
        np.save(os.path.join(OUT_DIR, f"{base}_raw.npy"), raw_seq)

        # 2) 제공된 방법
        target_seq = create_height_corrected_target(raw_seq)
        np.save(os.path.join(OUT_DIR, f"{base}_target.npy"), target_seq)
        export_unity_csv(target_seq, os.path.join(OUT_DIR, f"{base}_target.csv"))

        img_seq, fps = load_image_keypoints(path)
        video_frames = load_video_frames(path)

        # 3) 실험 B: 원인 1 해결 (p1_2만 수정, world 좌표만 사용)
        global_seq = create_global_ground_target(raw_seq)
        np.save(os.path.join(OUT_DIR, f"{base}_improved1.npy"), global_seq)

        results = [("A: 제공 방법", target_seq), ("B: 전체 기준 바닥", global_seq)]

        # 4) 실험 C: 원인 2까지 해결 (2D 좌표가 있을 때만)
        improved_seq = None
        if img_seq is None:
            print("※ 2D 좌표가 없는 npz입니다. p1_1_extract_with_2d.py로 다시 추출하면 실험 C가 적용됩니다.")
        else:
            if len(img_seq) != len(raw_seq):
                raise ValueError("3D와 2D 프레임 수가 다릅니다.")
            improved_seq = create_root_restored_target(raw_seq, img_seq, fps)
            np.save(os.path.join(OUT_DIR, f"{base}_improved2.npy"), improved_seq)
            export_unity_csv(improved_seq, os.path.join(OUT_DIR, f"{base}_improved2.csv"))
            # ⑤(바닥 뚫림 보정) 전 결과도 함께 평가해서 보정 효과를 비교
            before_floor_fix = create_root_restored_target(raw_seq, img_seq, fps, fix_floor=False)
            results.append(("C-1: 루트 복원 (⑤ 전)", before_floor_fix))
            results.append(("C: 루트 복원", improved_seq))

        # 5) 지표 비교
        for label, seq in results:
            summary, per_jump = jump_metrics(seq, video_frames, fps)
            metric_rows.append({"영상": base, "방법": label, **summary})
            for row in per_jump:
                jump_rows.append({"영상": base, "방법": label, **row})

    if metric_rows:
        table = pd.DataFrame(metric_rows)
        print("\n" + table.drop(columns=["영상"]).to_string(index=False))
        table_path = os.path.join(OUT_DIR, "jump_metrics.xlsx")
        # 엑셀 파일 하나에 시트 두 개로 저장: 요약 / 점프별
        with pd.ExcelWriter(table_path) as writer:
            table.to_excel(writer, sheet_name="요약", index=False)
            pd.DataFrame(jump_rows).to_excel(writer, sheet_name="점프별", index=False)
        print(f"\n지표 저장 → {table_path}")

    print("\nDone processing all keypoint files.")

    if SHOW_VISER and paths:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=30)
        seq = np.load(os.path.join(OUT_DIR, f"{base}_improved2.npy"))
        vis.play_sequence(seq[::2])   # 60fps 데이터를 2프레임 중 1개만 골라 30fps로 재생


if __name__ == "__main__":
    main()
