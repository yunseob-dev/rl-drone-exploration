# dev3 지시문: 화면·장면·그래프

먼저 [`00-rules.md`](00-rules.md)를 읽는다. git 규칙, 소유권, 보고 형식이 거기 있다. 그다음 [`02-contracts.md`](02-contracts.md)를 읽는다. 여기 적힌 서명과 값은 모두 그 문서가 기준이다.

- 작업 폴더: `/Users/yunseobyuk/Documents/261130-rl-drone-exploration/.worktrees/dev3`
- 브랜치: `feat/viz`
- 기준 문서: `docs/research/00.Background/video-plan.md`
- 그림: [`03-flows.md`](03-flows.md)의 12
- 시험: [`04-test-plan.md`](04-test-plan.md)의 `render`, `record`, `plots`, `viewer`
- 참고 코드 (복사하지 말고 다듬어서): 배관 저장소 `/Users/yunseobyuk/Documents/261125-rl-pipe-routing/src/pipe_rl/`의 `render3d.py`, `record.py`, `plots.py`, `scripts/scene*.py`. 3D 화면은 배관 저장소의 작업 폴더 `/Users/yunseobyuk/Documents/261125-rl-pipe-routing/.worktrees/viewer`의 `src/pipe_rl/viewer.py`, `viewer_page.html`, `scripts/viewer.py`

환경과 평가 기록이 병합되기 전에는 `contract.fixture_building()`과 손으로 만든 `EpisodeTrace`로 개발하고 시험한다.

## 할 일

### 1. 그림 `src/drone_rl/render.py`

- `draw_top(building, known, cells, *, battery, battery0, cell_px=16)`: 위에서 본 지도와 배터리 막대.
  - 칸의 밝기는 "그 기둥에서 드러난 층의 비율"로 준다. 높이 6칸이 한 장에 겹치기 때문이다.
  - 모름은 회색, 드러난 빈칸은 밝게, 드러난 막힘은 어둡게. 드론이 지나온 길은 선, 드론은 점, 출발점은 표식.
- `draw_layers(building, known, cells, *, cell_px=8)`: 층별 그림을 아래층부터 나란히.
- 화면 없이 동작해야 한다.

### 2. 프레임과 GIF `src/drone_rl/record.py`

- `known_at(trace, t)`: `trace.reveal_step`에서 t걸음까지 드러난 지도를 만든다. 값은 `trace.building.grid`에서 읽는다.
- `trace_frames`, `side_by_side`, `write_gif`, `write_still` (`02-contracts.md` 13절)
- 나란히 놓을 때 두 판의 길이가 다르면 짧은 쪽의 마지막 프레임을 유지한다.
- 프레임마다 걸음 수, 탐사율, 남은 배터리, 귀환 여유를 글자로 적는다.

### 3. 그래프 `src/drone_rl/plots.py`

- `battery_curve`, `paired_bars`, `training_curve`, `margin_hist`, `height_hist` (`video-plan.md`의 "결과 그래프")
- 판정 값은 다시 계산하지 않는다. `evaluate.paired_verdict`와 `evaluate.summarize`의 결과를 그린다.
- 탐사율은 귀환 성공률과 함께 그린다.
- 한글 글꼴이 깨지지 않는지 확인용 그림으로 본다.

### 4. 3D 화면 `src/drone_rl/viewer.py`, `viewer_page.html`, `scripts/viewer.py` → **사용자 확인 뒤 병합**

- `build_payload(trace) -> dict`: 건물, 걸음마다의 드론 칸, `reveal_step`, 배터리, 탐사율.
- 화면: 모름 칸은 흐린 회색, 드러난 칸은 실제 모양. 걸음 슬라이더와 재생 단추. 돌려 볼 수 있어야 한다.
- `scripts/viewer.py --policy <지정> --building stage4:<seed> --battery L0.5`: `127.0.0.1`에서만 연다.
- plotly는 `viewer.py` 안에서만 import한다.
- 사용자가 직접 보는 결과물이다. 병합 전에 조율 세션을 거쳐 사용자 확인을 받는다.

### 5. 장면 `scripts/scene*.py` (평가 도구가 병합된 뒤)

| 장면 폴더 | 스크립트 | 필요한 것 |
|---|---|---|
| `scene1_intro` | `scene1_intro.py` | 규칙 기반 탐사 한 판 |
| `scene2_frontier` | `scene2_frontier.py` | `nearest` 한 판 |
| `scene3_training` | `scene3_training.py` | 체크포인트 0, 25, 50, 100% |
| `scene4_curriculum` | `scene4_curriculum.py` | 단계별 대표 건물 |
| `scene5_side_by_side` | `scene5_side_by_side.py` | 가설 판정 기록 (정책, 규칙) |
| `scene6_turn_back` | `scene6_turn_back.py` | 같은 기록, 걸음마다의 귀환 여유 |
| `scene7_failures` | `scene7_failures.py` | 정책이 `battery_out`으로 끝난 판 |
| `scene8_altitude` | `scene8_altitude.py` | 걸음마다의 높이 |
| `graphs` | `scene_graphs.py` | 평가 기록, 학습 기록 |

- 장면의 건물은 `video-plan.md`의 "장면 건물을 고르는 규칙"으로 고른다. **보기 좋은 것을 골라내지 않는다.**
- 고른 규칙과 "몇 개 중 몇 개"를 장면 폴더의 `selection.json`에 남기고 화면에도 적는다.
- 기록에서 장면을 만들 때는 `rollout.replay`로 판을 다시 굴린다. 다시 굴린 판의 탐사율이 기록과 다르면 멈추고 조율 세션에 알린다.
- 확인용 그림과 가짜 자료로 만든 그림은 `scene_dir("dev3_check")`에 둔다. 진짜 결과로 만든 것만 장면 폴더에 둔다.

## 하지 말 것

- `contract.py`, `rollout.py`, `pyproject.toml`을 직접 고치지 않는다 (필요하면 조율 세션에 요청).
- 건물 생성기, 환경, 규칙 기반 탐사, 평가 코드를 만들지 않는다 (dev1, dev2 담당).
- 화면의 글자에 "LiDAR"라고만 쓰지 않는다. "LiDAR를 흉내 낸 시선 계산"이다.
- 가짜 자료로 만든 그림을 진짜 장면 폴더에 두지 않는다.
