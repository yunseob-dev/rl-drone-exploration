# dev3 지시문: 화면·장면·그래프

먼저 [`00-rules.md`](00-rules.md)를 읽는다. git 규칙, 소유권, 보고 형식이 거기 있다. 그다음 [`02-contracts.md`](02-contracts.md)를 읽는다. 여기 적힌 서명과 값은 모두 그 문서가 기준이다.

- 세션: 클라우드 세션 `drone-dev3`. 저장소의 `develop`에서 시작한다.
- 브랜치: `feat/viz`. 처음에 `git checkout -b feat/viz`(있으면 `git checkout feat/viz`), 작업 단위마다 커밋하고 `git push -u origin feat/viz`.
- 기준 문서: `docs/research/00.Background/video-plan.md`
- 그림: [`03-flows.md`](03-flows.md)의 12
- 시험: [`04-test-plan.md`](04-test-plan.md)의 `render`, `record`, `plots`, `viewer`

환경과 평가 기록이 병합되기 전에는 `contract.fixture_building()`, 손으로 만든 `EpisodeTrace`, 가짜 환경 `drone_rl.fake_env.FakeEnv`로 굴린 trace로 개발하고 시험한다.

## 할 일

### 1. 그림 `src/drone_rl/render.py`

- `draw_top(building, known, cells, *, battery, battery0, cell_px=16)`: 위에서 본 지도와 배터리 막대.
  - 기둥의 색은 `02-contracts.md` 13절의 식으로 정한다: 드러난 층이 없으면 회색, 드러난 층이 모두 빈칸이면 밝게, 모두 막힘이면 어둡게, 드러난 비율이 낮을수록 회색에 가깝게.
  - 드론이 지나온 길은 선, 드론은 점(`cells[-1]`), 출발점은 표식.
  - 출력 크기는 `building.size`와 `cell_px`로만 정해진다.
- `draw_layers(building, known, cells, *, cell_px=8)`: 층별 그림을 아래층부터 가로로 나란히. 드론과 길은 드론이 있는 층에 그린다.
- `caption(frame, lines)`: 프레임 아래에 글자 줄을 붙인다. 프레임 글자는 숫자와 짧은 영어 약어다. pygame은 이 파일 안에서만 쓴다.
- 화면 없이 동작해야 한다 (`SDL_VIDEODRIVER=dummy`).

### 2. 프레임과 GIF `src/drone_rl/record.py`

- `known_at(trace, t)`: `trace.reveal_step`에서 t걸음까지 드러난 지도를 만든다. 값은 `trace.building.grid`에서 읽는다.
- `trace_frames(trace, *, view="top", title=None)`, `side_by_side(traces, labels, *, title=None)`, `write_gif`, `write_still` (`02-contracts.md` 13절)
- 나란히 놓을 때 두 판의 길이가 다르면 짧은 쪽의 마지막 프레임을 유지한다. 프레임 크기는 모두 같다.
- 프레임마다 걸음 수, 탐사율, 남은 배터리, 귀환 여유(`battery[t] − dist_home[t]`)를 적는다. 마지막 프레임에 `LANDED` 또는 `BATTERY OUT`.

### 3. 그래프 `src/drone_rl/plots.py`

- `battery_curve`, `paired_bars`, `training_curve`, `margin_hist`, `height_hist` (`02-contracts.md` 13절의 서명). 모두 matplotlib `Figure`를 돌려준다. 저장은 부른 쪽이 한다.
- 판정 값은 다시 계산하지 않는다. `evaluate.summarize`(키 `SUMMARY_KEYS`)와 `evaluate.paired_verdict`(키 `VERDICT_KEYS`, 건물별 차이는 `diffs`)의 결과를 그린다. evaluate가 병합되기 전에는 그 키로 손으로 만든 dict로 시험한다.
- 탐사율은 귀환 성공률과 함께 그린다.
- 한글 글꼴을 13절의 순서로 찾는다. 깨지지 않는지 확인용 그림으로 본다.
- 클라우드 컨테이너에는 한글 글꼴이 없다. 그래프를 만들기 전에 그 컨테이너에서 `apt-get install -y fonts-nanum`을 한다 (컨테이너가 새로 만들어지면 다시 한다). 글꼴을 찾지 못하면 경고만 내고 멈추지 않는다.

### 4. 3D 화면 `src/drone_rl/viewer.py`, `viewer_page.html`, `scripts/viewer.py` → **사용자 확인 뒤 병합**

- 3-3a: `build_payload(trace) -> dict`: 건물, 걸음마다의 드론 칸, `reveal_step`, 배터리, 탐사율. `viewer_page.html`.
- 화면의 칸: 드러난 막힘은 불투명, 아직 모르는 실제 막힘은 흐린 회색 반투명, 빈칸은 그리지 않는다 (13절). 걸음 슬라이더와 재생 단추. 돌려 볼 수 있어야 한다.
- 3-3b: `scripts/viewer.py --policy <지정> --building stage4:<seed> --battery L0.5`: `127.0.0.1`에서만 연다. 환경, 생성기, 해석기가 병합된 뒤에 만든다.
- plotly는 `viewer.py` 안에서만 import한다.
- 사용자가 직접 보는 결과물이다. 병합 전에 조율 세션을 거쳐 사용자 확인을 받는다.

### 5. 장면 `scripts/scene*.py` (평가 도구가 병합된 뒤)

| 장면 폴더 | 스크립트 | 필요한 것 | 내는 것 |
|---|---|---|---|
| `scene1_intro` | `scene1_intro.py` | `nearest` 한 판 | 3D 화면 자동 녹화 MP4·GIF (`record_viewer.py`), `selection.json` |
| `scene2_frontier` | `scene2_frontier.py` | `nearest` 한 판 | GIF |
| `scene3_training` | `scene3_training.py` | 체크포인트 0, 25, 50, 100% | GIF 4개와 나란히 GIF |
| `scene4_curriculum` | `scene4_curriculum.py` | 단계별 대표 건물 | GIF |
| `scene5_side_by_side` | `scene5_side_by_side.py` | 가설 판정 기록 (정책, 규칙 (강)) | 나란히 GIF |
| `scene6_turn_back` | `scene6_turn_back.py` | 같은 기록, 걸음마다의 귀환 여유 | 나란히 GIF, 돌아서는 걸음의 정지 그림 |
| `scene7_failures` | `scene7_failures.py` | 정책이 `battery_out`으로 끝난 판 | GIF 2개 (줄이면 1개) |
| `scene8_altitude` | `scene8_altitude.py` | 정책 기록 | 3D 화면 자동 녹화 MP4·GIF, 층별 그림 GIF, `selection.json` |
| `graphs` | `scene_graphs.py` | 평가 기록, 학습 기록 | 그래프 1~5의 PNG, `EXP-02` 곡선 |

- 장면의 건물, 정책, 배터리는 `video-plan.md`의 "장면 건물을 고르는 규칙"으로 고른다. **보기 좋은 것을 골라내지 않는다.**
- 고른 규칙과 "몇 개 중 몇 개"를 장면 폴더의 `selection.json`에 남기고, `render.caption`이나 `title`로 화면에도 적는다.
- 기록에서 장면을 만들 때는 `rollout.replay(env, building, rec.battery0, rec.actions, expect=rec)`로 다시 굴린다. `ValueError`가 나면 멈추고 조율 세션에 알린다.
- 장면은 측정이 아니다. 평가 seed(`eval`)를 쓰지 않는다.
- **3D 영상** (결정 20): `scripts/record_viewer.py`가 `viewer.html`을 화면 없는 Chromium(`playwright`)으로 열어, 걸음 슬라이더와 카메라 각도를 프레임마다 직접 정해 찍고 `imageio`로 MP4(본편)·GIF(미리보기)로 합친다. 애니메이션 시간에 기대지 않아 같은 인자면 같은 프레임이 나온다. 브라우저는 `playwright` 기본 위치 → `DRONE_RL_CHROMIUM` → `/opt/pw-browsers/chromium-*/` 순서로 찾는다.
- 확인용 그림과 가짜 자료로 만든 그림은 `scene_dir("dev3_check")`에 둔다. 진짜 결과로 만든 것만 장면 폴더에 둔다.

## 하지 말 것

- `contract.py`, `rollout.py`, `pyproject.toml`을 직접 고치지 않는다 (필요하면 조율 세션에 요청).
- 건물 생성기, 환경, 규칙 기반 탐사, 평가 코드를 만들지 않는다 (dev1, dev2 담당).
- 화면의 글자에 "LiDAR"라고만 쓰지 않는다. "LiDAR를 흉내 낸 시선 계산"이다.
- 가짜 자료로 만든 그림을 진짜 장면 폴더에 두지 않는다.
