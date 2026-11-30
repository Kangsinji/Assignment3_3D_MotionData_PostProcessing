# Assignment 03 · 3D Motion Data Post-Processing

인공지능과머신러닝 01분반 · 예술공학부 20236157 강신지

크레용팝 「빠빠빠」 커버댄스 영상에서 BlazePose로 3D 모션 데이터를 추출하고, **점프가 표현되지 않는 문제**를 찾아 원인을 두 단계로 분석한 뒤 후처리 코드를 수정하여 해결했다.

---

## 1. 데이터

| 항목 | 내용 |
|---|---|
| 원본 영상 | 크레용팝 「빠빠빠」 커버댄스 (YouTube: https://youtu.be/LoXRQOECgFE) |
| 영상 정보 | 60fps, 8402프레임 (약 140초) |
| 추출 결과 | MediaPipe BlazePose 33개 관절, 인식 성공 8395프레임 (99.9%) |
| 분석 구간 | 50.5-55.1초 (영상 프레임 3030~3306), 다리를 편 채 6번 제자리 점프 |

※ 원본 영상 파일은 따로 올리지 않았고, 추출한 키포인트 파일만 포함했다.

---

## 2. 문제 정의

**점프가 표현되지 않는다.**
원본 영상에서는 댄서가 6번 점프하지만, 제공된 후처리(발끝 보정) 결과에서는 발이 바닥에서 떨어지는 순간이 한 번도 없었다. 착지할 때 무릎을 굽히는 동작은 보였지만, 몸 전체가 공중에 뜨는 동작은 보이지 않았다.

그 외에 발견한 문제(이번 과제에서는 다루지 않고 점프 문제를 깊게 분석하였다.)
1. 좌우로 이동해도 스켈레톤이 항상 가운데에 고정되어 있다.
2. 앞뒤로 이동해도 고정되고, 몸이 앞뒤로 떨리거나 팔이 앞으로 튀어나온다. (깊이 방향 불안정)
3. 마지막 부분에서 상체를 굽혔다 펴는 동작이 버벅거린다.

---

## 3. 원인 분석과 해결 방법

### 원인 1: 제공된 후처리가 프레임마다 발을 바닥에 붙인다
`create_height_corrected_target`은 프레임마다 두 발끝 중 낮은 쪽을 높이 0에 맞춘다. 발이 떠도 그 위치가 새 바닥이 되어 점프가 사라진다.

**해결 방법 1** · `p1_2_post_processing_modified1.py` → `create_global_ground_target()` 수정

| 수정 | 내용 | 이유 |
|---|---|---|
| 1 | 바닥 기준에 뒤꿈치(29, 30) 포함 | 발끝만 쓰면 뒤꿈치가 바닥 아래로 내려감 |
| 2 | 바닥 높이를 영상 전체에서 하나로 고정 (하위 10% 값) | 바닥이 고정돼야 바닥보다 높은 발이 그대로 남음. 최솟값 대신 하위 10%로 튀는 값의 영향을 줄임 |
| 3 | clamp 제거 | 관절 하나씩 0으로 올리면 뼈 길이가 달라지고 다리가 찌그러짐 |

**결과:** 다리 찌그러짐은 사라졌지만 점프는 여전히 표현되지 않았다. 오히려 점프 최고점(0.6cm)보다 착지 순간(4.2cm)에 발이 더 높아, 원본과 **엇박**으로 움직였다. → 문제가 후처리 방식만이 아니라 원본 데이터에 있다고 판단했다.

### 원인 2: 저장한 좌표에 몸 전체의 위치 정보가 없다
`pose_world_landmarks`는 골반을 원점(0, 0, 0)에 고정한 좌표라서, 점프해도 골반은 항상 원점이고 관절끼리의 상대적인 위치(자세)만 남는다. 다리를 편 채 뛰는 점프는 서 있는 자세와 거의 같아 데이터만으로는 구분할 수 없다.

**해결 방법 2** · 2D 화면 좌표로 몸 전체의 위치를 복원

| 단계 | 파일 / 함수 | 내용 |
|---|---|---|
| 1 | `p1_1_extract_with_2d.py` (새로 추가) | 3D 좌표와 함께 2D 화면 좌표(`pose_landmarks`), fps, 해상도를 저장 |
| 2 | `load_image_keypoints()` | 2D 좌표를 (프레임 수, 33, 2) 모양으로 불러옴 |
| 3-1 | `create_root_restored_target()` | 몸통 길이(어깨 중심~골반 중심)를 3D(미터)와 2D(픽셀)에서 재서 '1픽셀 = 몇 미터' 비율을 구함 (영상 전체 중앙값) |
| 3-2 | 〃 | 화면 속 골반이 평소 위치보다 올라간 만큼을 미터로 바꿔 모든 관절에 더함 (약 0.08초 이동평균으로 떨림만 정리) |
| 3-3 | 〃 | 바닥 높이를 영상 전체에서 하나로 고정 |
| 3-4 | 〃 | 바닥을 뚫은 프레임만 몸 전체를 들어 올림 (자세는 유지) |

3-4는 몸 전체 위치를 복원한 뒤 착지할 때 발이 바닥 아래로 내려가는 문제가 새로 생겨서 추가했다. 정면 촬영이라 무릎이 앞으로 굽는 정도(깊이 방향)가 3D에서 덜 계산되어, 몸은 내려갔는데 다리는 덜 접힌 상태가 된 것으로 보인다.

---

## 4. 결과

6번 점프의 최고점과 착지 순간에서 측정한 값이다. (`data/processed/jump_metrics.xlsx`)

| 방법 | 최고점 평균 발 높이 | 착지 평균 발 높이 | 최고점-착지 골반 높이 차이 | 바닥 아래 프레임 수 (-2cm) |
|---|---|---|---|---|
| A: 발끝 보정 (제공) | 0.0cm | 0.0cm | 8.0cm | 0 |
| B: 해결 방법 1 (바닥 고정) | 0.6cm | 4.2cm | 0.0cm | 349 |
| C-1: 점프 복원 (3-4 적용 전) | 21.0cm | -8.5cm | 36.6cm | 509 |
| **C: 해결 방법 2 최종** | **21.0cm** | **0.0cm** | **28.6cm** | **0** |

- 6번의 점프가 모두 표현되었고, 최고점에서 발이 평균 21cm 떠올랐다가 착지 때 바닥(0cm)에 닿는다.
- 공중에서 높고 착지할 때 낮아져 엇박이 사라졌다.
- 착지 때 바닥을 뚫던 문제(-8.5cm, 509프레임)는 3-4로 해결했다.
- A의 골반 높이 차이 8cm는 점프가 아니라 착지 때 무릎을 굽혀 몸이 내려간 차이다 (A의 발은 항상 0cm).

**결론:** 원인 1은 후처리 방식의 문제, 원인 2는 원본 데이터에 정보가 없는 문제였고, 두 가지를 모두 해결해야 점프가 표현된다.

### 전후 비교 영상 (`results/videos/`)

| 파일 | 내용 |
|---|---|
| `compare_0-140s.mp4` | 전체 구간: 원본 \| 보정 전 \| 발끝 보정 \| 발끝 보정(측면) |
| `compare_50-56s.mp4` | 점프 구간: 원본 \| 보정 전 \| 발끝 보정 \| 발끝 보정(측면) |
| `compare_fix1_50-56s.mp4` | 해결 방법 1 전후: 원본 \| 발끝 보정 \| 바닥 고정 \| 바닥 고정(측면) |
| `compare_fix2_50-56s.mp4` | 해결 방법 2 전후: 원본 \| 발끝 보정 \| 점프 복원 \| 점프 복원(측면) |
| `compare_all_fix_50-56s.mp4` | 세 결과 비교: 원본 \| A 발끝 보정 \| B 바닥 고정 \| C 점프 복원 |
| `Unity_visualization_video.mp4` | Unity 캐릭터로 A / B / C를 동시에 재생 |

### 한계
- 바닥을 하위 10% 값으로 정해서, 서 있을 때도 발이 바닥에서 몇 cm 떠 있는 프레임이 있다.
- '1픽셀 = 몇 미터' 비율은 몸통 길이로 계산한 근사값이고, 댄서가 카메라 쪽으로 다가오면 화면 속 골반 위치가 바뀌어 높이가 틀어질 수 있다.
- 앞뒤 이동은 2D 화면에 직접 나타나지 않아 복원하지 못했다.

---

## 5. 폴더 구조 & 파일 설명

```
├─ README.md
├─ scripts/
│   ├─ p1_create_raw_keypoints.py        # (제공) 유튜브 영상 다운로드 + 3D 키포인트 추출
│   ├─ p1_1_extract_with_2d.py           # (추가) 3D + 2D 좌표, fps, 해상도까지 추출
│   ├─ p1_2_post_processing.py           # (제공) 발끝 보정 = 비교 기준 A
│   ├─ p1_2_post_processing_modified1.py # 해결 방법 1 → _improved1 (B)
│   ├─ p1_2_post_processing_modified2.py # A, B, C 모두 생성 + 지표 계산 → _improved2 (C), jump_metrics.xlsx
│   └─ p1_3_compare_video.py             # (추가) 원본 영상과 스켈레톤을 같은 프레임으로 붙인 비교 영상
├─ unity/
│   ├─ BlazeDataExtraction.cs            # (수정) CSV로 캐릭터 재생
│   └─ BlazePoseDataFile.cs              # (수정) 파일 이름으로 CSV 불러오기
├─ data/
│   ├─ raw_keypoints/Bar_Bar_Bar.npz     # 추출한 키포인트 (data: 3D, image: 2D, fps, size)
│   └─ processed/                        # 후처리 결과 (.npy, Unity용 .csv), jump_metrics.xlsx
└─ results/videos/                       # 전후 비교 영상, Unity 영상
```

**processed 파일 이름**
- `_raw`: 보정 전 원본
- `_target`: A, 발끝 보정
- `_improved1`: B, 해결 방법 1 (바닥 고정)
- `_improved2`: C, 해결 방법 2 (점프 복원 + 바닥 뚫림 보정)
- `A_target.csv`, `B_improved1.csv`, `C_improved2.csv`: Unity에서 쓰기 위해 이름만 바꾼 CSV

---

## 6. 실행 방법

### 환경
- Python 3, `numpy`, `pandas`, `opencv-python`, `mediapipe`, `openpyxl`
- 비교 영상: `pillow`(한글 글자), `imageio-ffmpeg`(H.264 저장, 없으면 mp4v로 저장)
- `p1_2_post_processing.py`, `p1_2_post_processing_modified1.py`는 수업에서 제공한 `utils/viser_test.py`(Viser 시각화)를 import하므로 `utils` 폴더가 필요하다.

### 순서 (프로젝트 폴더에서 실행)
```bash
# 1) 3D + 2D 키포인트 추출 (data/raw_videos/Bar_Bar_Bar.mp4 필요)
python scripts/p1_1_extract_with_2d.py --name Bar_Bar_Bar

# 2) 후처리: A(제공), B(해결 방법 1), C(해결 방법 2)와 지표 표 생성
python scripts/p1_2_post_processing_modified2.py

# 3) 전후 비교 영상 (50~56초)
python scripts/p1_3_compare_video.py --name Bar_Bar_Bar --start 50 --end 56 --mode all
```

`p1_3_compare_video.py`의 `--mode`
- `raw_target`: 원본 | 보정 전 | 발끝 보정 | 발끝 보정(측면)
- `fix1`: 원본 | 발끝 보정 | 바닥 고정 | 바닥 고정(측면)
- `before_after`: 원본 | 발끝 보정 | 점프 복원 | 점프 복원(측면)
- `all`: 원본 | A | B | C

### Unity 시각화
1. `unity/`의 두 파일을 수업 Unity 프로젝트의 `Assets/Scripts/ExtractingEditor/BlazeDataExtraction.cs`, `Assets/Scripts/MotionDataFile/BlazePoseDataFile.cs`에 덮어쓴다.
2. CSV 세 개를 `Assets/MotionCSV/`에 넣는다.
3. 캐릭터 3개와 빈 오브젝트 3개를 만들고, 각 빈 오브젝트에 `Blaze Data Extraction`을 붙여 `Source Actor`와 `CSV 파일 이름`(`A_target.csv` 등)을 지정한다. 캐릭터는 씬에서 원하는 위치에 놓는다.
4. ▶ Play → Start Frame 2990, End Frame 3320 → `모든 캐릭터 동시 재생` 버튼

수정한 내용
- Start / End Frame, Frame Step(60fps CSV를 원래 속도로 재생) 설정 추가
- 믹사모 캐릭터 뼈 이름(`mixamorig1:LeftArm` 등)으로 관절 자동 연결
- 다리 길이로 `human_scale` 자동 계산, 발바닥을 바닥에 자동으로 맞추고 매 프레임 바닥 뚫림 방지
- CSV 파일 이름 지정, 여러 캐릭터 동시 재생
