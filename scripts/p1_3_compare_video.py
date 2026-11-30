"""
p1_3_compare_video.py
원본 영상 프레임과 3D 스켈레톤을 같은 프레임 번호로 나란히 붙여
비교 영상(mp4)으로 저장한다. 실시간 재생이 아니라 파일로 만들기 때문에
컴퓨터 속도와 상관없이 항상 원본과 정확히 맞는다.

화면 구성 (왼쪽 → 오른쪽)
  _improved2.npy가 있으면 (전후 비교 모드):
    [원본 영상] [제공 방법 정면] [개선 방법 정면] [개선 방법 측면]
    → 제공/개선 정면 두 칸은 같은 축척이라 높이 차이를 그대로 비교할 수 있음
  없으면:
    [원본 영상] [raw 정면] [target 정면] [target 측면]
  - 정면: x(좌우) - y(위아래)
  - 측면: z(앞뒤) - y(위아래)  → 깊이 떨림 확인용
  - 왼쪽 몸: 주황, 오른쪽 몸: 파랑 (좌우 뒤바뀜 확인용)
  - 사람 인식에 실패한 프레임은 빨간 글씨로 "NO DETECTION" 표시

사용법 (프로젝트 폴더에서)
  python scripts/p1_3_compare_video.py --name 영상이름
  python scripts/p1_3_compare_video.py --name 영상이름 --start 100 --end 130
    → 100초~130초 구간만 저장 (긴 영상은 문제 구간만 잘라 보는 게 편함)
  python scripts/p1_3_compare_video.py --name 영상이름 --start 50 --end 56 --mode raw_target
    → 원본 | 보정 전 | 발끝 보정 | 발끝 보정 측면
  --mode fix1         → 원본 | 수정 전(발끝 보정) | 수정 후(바닥 고정) | 바닥 고정 측면  (원인 1 전후)
  --mode before_after → 원본 | 발끝 보정 | 점프 복원 | 점프 복원 측면                (원인 2까지 전후)
  --mode all          → 원본 | A 발끝 보정 | B 바닥 고정 | C 점프 복원                (세 실험 한 번에)
"""

import os
import argparse
from glob import glob, escape as glob_escape

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
COMPARE_DIR = os.path.join(ROOT, "data", "compare")

# BlazePose 33개 관절 연결 (왼쪽/오른쪽/가운데 구분)
LEFT_BONES = [(11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
              (23, 25), (25, 27), (27, 29), (29, 31), (27, 31)]
RIGHT_BONES = [(12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
               (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]
CENTER_BONES = [(11, 12), (11, 23), (12, 24), (23, 24),
                (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)]

COLOR_LEFT = (0, 140, 255)     # 주황 (BGR)
COLOR_RIGHT = (255, 120, 0)    # 파랑
COLOR_CENTER = (90, 90, 90)
COLOR_GROUND = (180, 180, 180)

# 아래쪽 정보 막대 높이(픽셀)
INFO_BAR = 44

# 한글 글꼴 (OpenCV의 cv2.putText는 한글을 못 쓰므로 PIL로 그린다)
FONT_CANDIDATES = [
    "C:/Windows/Fonts/malgun.ttf",                          # Windows 맑은 고딕
    "C:/Windows/Fonts/gulim.ttc",                           # Windows 굴림
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",           # macOS
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",      # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
_font_cache = {}


def get_font(size):
    if size not in _font_cache:
        for path in FONT_CANDIDATES:
            if os.path.exists(path):
                _font_cache[size] = ImageFont.truetype(path, size)
                break
        else:
            raise FileNotFoundError("한글 글꼴을 찾지 못했습니다. FONT_CANDIDATES에 글꼴 경로를 추가하세요.")
    return _font_cache[size]


def draw_texts(img_bgr, items):
    """items: [(글자, (x, y), 크기, (R, G, B)), ...] → 한글 글자를 그린 BGR 이미지"""
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for text, xy, size, color in items:
        # 흰 테두리를 둘러서 밝은 배경(영상) 위에서도 잘 보이게
        d.text(xy, text, font=get_font(size), fill=color, stroke_width=2, stroke_fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


class VideoOut:
    """
    윈도우 기본 '미디어 플레이어'와 파워포인트에서 재생되도록 H.264 코덱으로 저장한다.
    (OpenCV 기본 'mp4v' 코덱은 윈도우에서 0xC00D36C4 오류로 재생되지 않는 경우가 많음)
    imageio-ffmpeg가 없으면 mp4v로 저장하고 안내를 출력한다.
      설치: python -m pip install imageio-ffmpeg
    """

    def __init__(self, path, fps, width, height):
        try:
            import imageio_ffmpeg
            self.gen = imageio_ffmpeg.write_frames(
                path, (width, height), fps=fps, codec="libx264",
                pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=8,
                macro_block_size=1)
            self.gen.send(None)
            self.cv_writer = None
        except ImportError:
            print("※ imageio-ffmpeg가 없어 mp4v 코덱으로 저장합니다. 윈도우 기본 플레이어에서 안 열리면 "
                  "'python -m pip install imageio-ffmpeg' 설치 후 다시 실행하거나 VLC로 여세요.")
            self.gen = None
            self.cv_writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    def write(self, frame_bgr):
        if self.gen is not None:
            self.gen.send(np.ascontiguousarray(frame_bgr[:, :, ::-1]))   # BGR → RGB
        else:
            self.cv_writer.write(frame_bgr)

    def release(self):
        if self.gen is not None:
            self.gen.close()
        else:
            self.cv_writer.release()


def find_file(name, folder, ext):
    """folder 아래(하위 폴더 포함)에서 name.ext 파일을 찾는다."""
    direct = os.path.join(folder, f"{name}{ext}")
    if os.path.exists(direct):
        return direct
    # 이름에 [ ] 같은 특수문자가 있어도 찾을 수 있도록 escape 처리
    found = glob(os.path.join(glob_escape(folder), "**", glob_escape(f"{name}{ext}")), recursive=True)
    if not found:
        raise FileNotFoundError(f"{name}{ext} 파일을 {folder}에서 찾지 못했습니다.")
    return found[0]


def load_npz_with_frames(npz_path):
    """
    .npz를 읽어서 (프레임 번호 배열, (T,33,3) 좌표)를 돌려준다.
    p1_2의 load_raw_keypoints와 같은 순서(프레임 번호 오름차순)라서
    _target.npy의 i번째 프레임 = frames[i]번째 영상 프레임이 된다.
    """
    data = np.load(npz_path, allow_pickle=True)["data"]
    frame_col = data[:, 0].astype(int)
    landmark_col = data[:, 1].astype(int)
    xyz = data[:, 2:5].astype(float)

    frames = np.unique(frame_col)
    seq = np.zeros((len(frames), 33, 3))
    index_of = {f: i for i, f in enumerate(frames)}
    for f, lm, p in zip(frame_col, landmark_col, xyz):
        seq[index_of[f], lm] = p
    return frames, seq


class Panel:
    """스켈레톤 한 칸. 시퀀스 전체 범위로 크기를 한 번만 정해서 프레임마다 확대/축소되지 않게 한다."""

    def __init__(self, seq, axis_h, size, title, draw_ground=False, bounds_seq=None, ground_y=0.0):
        self.axis_h = axis_h          # 가로축으로 쓸 좌표 (0=x, 2=z)
        self.size = size
        self.title = title
        self.draw_ground = draw_ground
        self.ground_y = ground_y      # 바닥선을 그릴 높이 (보정 결과는 0, 보정 전은 참고용 바닥)

        # bounds_seq를 주면 그 데이터 범위로 축척을 정함 (여러 칸을 같은 축척으로 맞출 때)
        ref = seq if bounds_seq is None else bounds_seq
        h_vals = ref[:, :, axis_h]
        v_vals = ref[:, :, 1]
        # 튀는 값 때문에 화면이 너무 작아지지 않도록 1~99% 범위 사용
        h_lo, h_hi = np.percentile(h_vals, [1, 99])
        v_lo, v_hi = np.percentile(v_vals, [1, 99])
        if draw_ground:
            v_lo = min(v_lo, ground_y)
        span = max(h_hi - h_lo, v_hi - v_lo) * 1.3 + 1e-6
        self.scale = size / span
        self.h_center = (h_lo + h_hi) / 2
        self.v_center = (v_lo + v_hi) / 2

    def to_px(self, h, v):
        px = int(self.size / 2 + (h - self.h_center) * self.scale)
        py = int(self.size / 2 - (v - self.v_center) * self.scale)
        return px, py

    def draw(self, pts):
        img = np.full((self.size, self.size, 3), 255, np.uint8)

        if self.draw_ground:
            _, gy = self.to_px(0, self.ground_y)
            cv2.line(img, (0, gy), (self.size, gy), COLOR_GROUND, 1)
            cv2.putText(img, "y = 0", (8, gy - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (120, 120, 120), 1, cv2.LINE_AA)

        if pts is not None:
            for bones, color in [(CENTER_BONES, COLOR_CENTER),
                                 (LEFT_BONES, COLOR_LEFT),
                                 (RIGHT_BONES, COLOR_RIGHT)]:
                for a, b in bones:
                    pa = self.to_px(pts[a, self.axis_h], pts[a, 1])
                    pb = self.to_px(pts[b, self.axis_h], pts[b, 1])
                    cv2.line(img, pa, pb, color, 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, self.to_px(p[self.axis_h], p[1]), 3, (40, 40, 40), -1)

        return img   # 제목(한글)은 main에서 PIL로 한꺼번에 그림


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="영상 이름 (확장자 제외)")
    parser.add_argument("--start", type=float, default=0, help="시작 시간(초)")
    parser.add_argument("--end", type=float, default=None, help="끝 시간(초)")
    parser.add_argument("--out_fps", type=float, default=30, help="저장할 영상 fps")
    parser.add_argument("--height", type=int, default=480, help="출력 영상 세로 크기")
    parser.add_argument("--mode", choices=["auto", "raw_target", "fix1", "before_after", "all"],
                        default="auto",
                        help="raw_target: 원본|보정 전|발끝 보정|발끝 보정 측면 / "
                             "fix1: 원본|발끝 보정(수정 전)|바닥 고정(수정 후)|바닥 고정 측면 / "
                             "before_after: 원본|발끝 보정|점프 복원|점프 복원 측면 / "
                             "all: 원본|발끝 보정|바닥 고정|점프 복원 / "
                             "auto: 있는 파일에 맞춰 자동 선택")
    args = parser.parse_args()

    video_path = find_file(args.name, RAW_VIDEO_DIR, ".mp4")
    npz_path = find_file(args.name, RAW_KEYPOINTS_DIR, ".npz")
    target_path = os.path.join(PROCESSED_DIR, f"{args.name}_target.npy")
    improved_path = os.path.join(PROCESSED_DIR, f"{args.name}_improved2.npy")
    global_path = os.path.join(PROCESSED_DIR, f"{args.name}_improved1.npy")

    frames, raw_seq = load_npz_with_frames(npz_path)

    def load_processed(path, label):
        if not os.path.exists(path):
            return None
        seq = np.load(path)
        if len(seq) != len(frames):
            raise ValueError(f"{label}.npy와 npz의 프레임 수가 다릅니다. p1_2를 다시 실행하세요.")
        return seq

    target_seq = load_processed(target_path, "target")      # 실험 A: 제공된 발끝 보정
    global_seq = load_processed(global_path, "improved1")   # 실험 B: 바닥 고정 (원인 1 해결)
    improved_seq = load_processed(improved_path, "improved2")  # 실험 C: 점프 복원 (원인 2 해결)

    mode = args.mode
    if mode == "auto":
        if improved_seq is not None:
            mode = "before_after"
        elif global_seq is not None:
            mode = "fix1"
        else:
            mode = "raw_target"

    need = {"fix1": [("target", target_seq), ("improved1", global_seq)],
            "before_after": [("target", target_seq), ("improved2", improved_seq)],
            "all": [("target", target_seq), ("improved1", global_seq), ("improved2", improved_seq)]}
    for label, seq in need.get(mode, []):
        if seq is None:
            raise FileNotFoundError(f"{args.name}_{label}.npy가 없습니다. p1_2를 먼저 실행하세요."
                                    + (" (improved2는 2D 좌표로 다시 추출해야 생김)" if label == "improved2" else ""))
    print(f"화면 구성: {mode}")

    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 인식 실패 프레임 통계 (보고서용)
    missing = total - len(frames)
    print(f"영상: fps={video_fps:.1f}, 전체 {total}프레임")
    print(f"인식 성공 {len(frames)}프레임 / 인식 실패 {missing}프레임 ({missing / total * 100:.1f}%)")

    step = max(1, round(video_fps / args.out_fps))
    start_f = int(args.start * video_fps)
    end_f = int(args.end * video_fps) if args.end else total

    H = args.height
    # (칸, 그 칸에 그릴 데이터) 목록
    if mode == "fix1":
        # 원인 1 수정 전/후: 같은 축척이라 발 높이 차이를 그대로 비교할 수 있음
        both = np.concatenate([target_seq, global_seq])
        layout = [
            (Panel(target_seq, 0, H, "수정 전: 발끝 보정 (정면)", True, bounds_seq=both), target_seq),
            (Panel(global_seq, 0, H, "수정 후: 바닥 고정 (정면)", True, bounds_seq=both), global_seq),
            (Panel(global_seq, 2, H, "수정 후: 바닥 고정 (측면)", True), global_seq),
        ]
    elif mode == "before_after":
        both = np.concatenate([target_seq, improved_seq])
        layout = [
            (Panel(target_seq, 0, H, "발끝 보정 (정면)", True, bounds_seq=both), target_seq),
            (Panel(improved_seq, 0, H, "점프 복원 (정면)", True, bounds_seq=both), improved_seq),
            (Panel(improved_seq, 2, H, "점프 복원 (측면)", True), improved_seq),
        ]
    elif mode == "all":
        allseq = np.concatenate([target_seq, global_seq, improved_seq])
        layout = [
            (Panel(target_seq, 0, H, "A: 발끝 보정 (정면)", True, bounds_seq=allseq), target_seq),
            (Panel(global_seq, 0, H, "B: 바닥 고정 (정면)", True, bounds_seq=allseq), global_seq),
            (Panel(improved_seq, 0, H, "C: 점프 복원 (정면)", True, bounds_seq=allseq), improved_seq),
        ]
    else:
        # 보정 전 데이터의 y = 0 선을 그린다.
        # 보정 전에는 골반이 원점(0,0,0)이라 이 선이 골반을 지나고, 발끝은 선 아래(음수)에 있다.
        # → 발끝이 0이 아니라는 것, 즉 발끝 보정이 필요하다는 것을 보여줌
        layout = [(Panel(raw_seq, 0, H, "보정 전 (정면)", True, ground_y=0.0), raw_seq)]
        if target_seq is not None:
            layout.append((Panel(target_seq, 0, H, "발끝 보정 (정면)", True), target_seq))
            layout.append((Panel(target_seq, 2, H, "발끝 보정 (측면)", True), target_seq))
        else:
            print("※ target.npy가 없어서 보정 전만 표시합니다. (p1_2를 먼저 실행하면 함께 표시됨)")

    os.makedirs(COMPARE_DIR, exist_ok=True)
    safe_name = args.name if args.name.isascii() else "compare"   # 한글 경로 저장 오류 방지
    suffix = "" if mode == "raw_target" else f"_{mode}"
    out_path = os.path.join(COMPARE_DIR,
                            f"{safe_name}{suffix}_{int(args.start)}-{int(end_f / video_fps)}s.mp4")

    frame_to_idx = {f: i for i, f in enumerate(frames)}
    writer = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    f = start_f

    while f < end_f:
        ret, frame = cap.read()
        if not ret:
            break
        if (f - start_f) % step == 0:
            w = int(frame.shape[1] * H / frame.shape[0])
            video_img = cv2.resize(frame, (w, H))

            i = frame_to_idx.get(f)
            tiles = [video_img]
            for panel, seq in layout:
                tiles.append(panel.draw(seq[i] if i is not None else None))
            canvas = np.hstack(tiles)

            # 아래쪽 정보 막대 추가
            bar = np.full((INFO_BAR, canvas.shape[1], 3), 245, np.uint8)
            canvas = np.vstack([canvas, bar])

            # 칸 제목
            texts = [("원본 영상", (10, 8), 20, (0, 0, 0))]
            x0 = w
            for panel, _ in layout:
                texts.append((panel.title, (x0 + 10, 8), 20, (0, 0, 0)))
                x0 += panel.size
            # 원본 영상 밑: 프레임 번호와 시간
            texts.append((f"원본 영상 프레임 번호: {f}    영상 시간: {f / video_fps:.2f}초",
                          (10, H + 10), 20, (0, 0, 0)))
            if i is None:
                texts.append(("인식 실패", (w + 10, 40), 22, (220, 0, 0)))
            canvas = draw_texts(canvas, texts)

            # H.264 저장을 위해 가로/세로를 짝수로 맞춤
            ph, pw = canvas.shape[0] % 2, canvas.shape[1] % 2
            if ph or pw:
                canvas = cv2.copyMakeBorder(canvas, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=(245, 245, 245))

            if writer is None:
                writer = VideoOut(out_path, video_fps / step, canvas.shape[1], canvas.shape[0])
            writer.write(canvas)
        f += 1

    cap.release()
    if writer is not None:
        writer.release()
        print(f"비교 영상 저장 → {out_path}")
    else:
        print("저장할 프레임이 없습니다. --start / --end 값을 확인하세요.")


if __name__ == "__main__":
    main()
