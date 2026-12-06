# 시험 계획

모듈마다 무엇을 시험으로 고정하는지 적는다. 여기 있는 시험이 없으면 그 모듈은 병합하지 않는다.

## 1. 규칙

- 시험 파일은 `tests/test_<모듈>.py`다. 소유는 모듈과 같다.
- 실행: 저장소 뿌리에서 `uv run pytest -q`. 전체가 2분 안에 끝나야 한다. 오래 걸리는 시험에는 `@pytest.mark.slow`를 붙인다. `pyproject.toml`이 기본 실행에서 뺀다 (`uv run pytest -q -m slow`로 따로 돌린다). 병합 요청 전에는 slow 시험도 한 번 돌리고 결과를 보고에 적는다.
- 시험은 결정적이어야 한다. 난수는 고정 seed의 생성기로만 뽑는다.
- 시험에서 건물이 필요하면 먼저 `contract.fixture_building()`을 쓴다. 생성기가 필요한 시험만 `building.stage_building`을 쓴다.
- 가설 판정 seed(`HYP_SEEDS`)와 평가 seed(`EVAL_SEEDS`)의 건물을 **굴리는** 시험을 쓰지 않는다. 건물의 해시를 확인하는 것은 된다.
- 다른 세션의 모듈이 아직 없으면, 약속(`02-contracts.md`)을 따르는 가짜를 쓴다. 환경은 `drone_rl.fake_env.FakeEnv`를 쓴다 (센서가 이웃 6칸만 보지만, 드러난 빈칸이 드론과 이어지고 `dist_home`이 BFS와 같다는 성질은 지킨다). 다른 가짜는 시험 안에 만든다. 병합된 뒤에 진짜로 바꾼다.
- 생성기가 필요한 시험의 건물은 학습 seed 범위의 고정 seed(예: `range(100, 120)`)로 만든다.

## 2. 늘 성립해야 하는 것

모듈을 가로지르는 성질이다. 번호 옆의 시험 파일이 그 성질을 고정한다.

| # | 성질 | 시험 파일 |
|---|---|---|
| 1 | 같은 `(size, seed, height, 인자)`면 같은 건물이다 | `test_building.py` |
| 2 | 바닥 평면은 높이와 가구에 따라 달라지지 않는다 | `test_building.py` |
| 3 | `mapgen.generate`의 출력은 문 위치 함수를 더하기 전과 같다 | `test_mapgen.py` |
| 4 | 보이는 빈칸은 드론 칸과 실제 지도의 빈칸을 거쳐 6방향으로 이어져 있다 | `test_sensor.py` |
| 5 | 본 지도의 `K_FREE`는 실제 `FREE`, `K_BLOCKED`는 실제 `WALL`이다 | `test_env.py` |
| 6 | 탐사율은 걸음마다 줄지 않고 0 이상 1 이하다 | `test_env.py` |
| 7 | 드론이 있는 칸은 `K_FREE`이고 `dist_home[pos] ≥ 0`이다 | `test_env.py` |
| 8 | `dist_home`은 `bfs_distances3(passable(known), start)`와 같다 | `test_homing.py`, `test_env.py` |
| 9 | 한 판의 보상 합은 `R_REVEAL × 유효 탐사율`이다 (`pytest.approx(abs=1e-9)`) | `test_env.py` |
| 10 | 모든 행동이 막힌 마스크는 나오지 않는다 | `test_env.py` |
| 11 | 이동 마스크는 드론이 본 지도만으로 계산한 것과 같다 | `test_env.py` |
| 12 | 규칙 기반 탐사 다섯 방법(`random`, `nearest`, `gain`, `gainlos`, `oracle`)은 반드시 돌아온다 | `test_frontier.py` |
| 13 | 규칙 기반 탐사는 아직 보지 않은 실제 지도에 따라 달라지지 않는다 | `test_frontier.py` |
| 14 | 같은 건물, 배터리, 정책이면 같은 판이다 | `test_rollout.py`, `test_frontier.py` |
| 15 | `replay`로 다시 굴린 판은 원래 판과 같다 | `test_rollout.py` |
| 16 | `EpisodeRecord`는 CSV를 거쳐도 같은 값이다 | `test_contract.py` |
| 17 | `reveal_step[c] ≥ 0` ⟺ `known[c] != K_UNKNOWN`이고, 값은 그 칸이 처음 드러난 걸음이다 | `test_env.py` |
| 18 | 평가 기록 이름은 `record_name`으로만 만들고, 방법·run·pct·shield·묶음·배터리·반경이 다르면 이름도 다르다 | `test_contract.py`, `test_evaluate.py` |

13번을 시험하는 법: 드론이 본 칸은 그대로 두고 보지 않은 칸의 실제 지도만 바꾼 건물 둘을 만든다. 같은 `ExploreState`를 주었을 때 정책의 행동이 같아야 한다.

## 3. 모듈별 시험

### `contract.py`, `rollout.py` (조율 세션)

| # | 시험 |
|---|---|
| 1 | `fixture_building()`의 모양, 출발점이 빈칸, `n_reachable`과 `floor_cells`가 손으로 센 값과 같다 |
| 2 | `finish_building`이 막힌 출발점을 거부한다 |
| 3 | `passable`이 `K_FREE`만 `FREE`로 바꾼다 |
| 4 | `battery_for`가 1 이상이고 수준에 따라 늘어난다 |
| 5 | `STAGES`의 번호가 1부터 이어지고, 3단계와 4단계의 `gen`이 같다 |
| 6 | seed 묶음이 서로 겹치지 않는다 |
| 7 | `EpisodeRecord`가 `to_row` → `from_row`로 돌아온다 (`None`, `bool`, `actions` 포함) |
| 8 | 경로 함수가 `OUTPUT_ROOT` 아래를 가리킨다 (`.worktrees/` 안에서 불러도 저장소 뿌리의 `outputs/`) |
| 9 | 약속을 따르는 가짜 환경으로 `run_episode`가 한 판을 끝까지 굴리고, `EpisodeTrace`의 길이들이 맞는다 |
| 10 | `needs_truth`가 있는 정책에만 `begin`이 불린다 |
| 11 | `replay`가 `run_episode`와 같은 `EpisodeTrace`를 낸다. `expect`로 준 기록과 다르면 `ValueError` |
| 12 | `EVAL_RECORD_COLUMNS`가 `02-contracts.md` 3절의 열과 순서가 같다. `record_name`이 이름 규칙의 예와 같고 서로 겹치지 않는다 |
| 13 | `write_run_meta`가 커밋, 버전, 인자를 `meta.json`에 쓴다 |

### `mapgen.py`의 문 위치 (dev1) — `tests/test_mapgen.py`

| # | 시험 |
|---|---|
| 1 | 단계 1~3의 인자로 seed 50개: `generate_with_doors`의 평면이 `generate`의 평면과 칸 단위로 같다 |
| 2 | 문 칸은 모두 빈칸이고 벽 선 위에 있다 (`02-contracts.md` 6절 1번: 뚫은 칸 가운데 기둥을 놓은 뒤에도 빈칸인 칸) |
| 3 | 문 칸을 모두 막으면 방이 서로 떨어진다 (방이 둘 이상인 평면에서) |
| 4 | 변경 전 `generate`로 만든 평면 묶음의 해시가 그대로다 (해시는 변경 전에 구해 시험에 적는다) |

### `building.py` (dev1)

| # | 시험 |
|---|---|
| 1 | 2절의 1번, 2번 |
| 2 | 문 칸에서 `z ≥ height − lintel_depth`는 막혔고 그 아래는 뚫렸다. `lintel_depth = 0`이면 문 기둥 전체가 뚫렸다. `lintel_depth ≥ height`는 `ValueError` |
| 3 | 선반, 책상, 보가 `02-contracts.md` 6절의 높이만 막는다 |
| 4 | 출발점이 `z = 0`의 빈칸이고 그 기둥에 가구가 없다 (문 위 벽은 가구가 아니다) |
| 5 | 통째로 막힌 기둥이 가구 때문에 새로 생기지 않는다 |
| 6 | 가구를 놓기 전에 갈 수 있던 바닥 칸의 기둥에, 놓은 뒤에도 갈 수 있는 칸이 하나 이상 있다 |
| 7 | `params`에 `n_reachable`, `floor_cells`, `generator`, 모든 인자가 있다 |
| 8 | 단계 1~4에서 seed 50개가 예외 없이 만들어진다 |
| 8a | 가구 막대가 문 칸과 문 칸에 4방향으로 맞닿은 칸을 지나지 않는다 |
| 9 | 3단계와 4단계의 같은 seed 건물이 같다 |
| 10 | **건물 고정**: `EXP-01`에서 인자를 확정한 뒤, 평가·검증·가설 판정 seed 건물의 해시를 시험에 적는다 |

### `sensor.py` (dev1)

| # | 시험 |
|---|---|
| 1 | `blockers`가 `02-contracts.md` 5절의 예시 다섯 줄과 같다 (사전순 목록) |
| 2 | `blockers(offset)`의 부호를 뒤집거나 축을 바꾸면 결과도 같이 뒤집히고 바뀐다 (대칭. 집합으로 비교) |
| 3 | 반경 6칸에서 `offsets`가 원점을 포함해 925개, 쌍이 6,978개다. `RayTable`의 필드 모양이 5절과 같다 |
| 4 | 빠른 구현(`visible`)이 `blockers`로 한 칸씩 따지는 기준 구현과 같다 (무작위 격자 100개) |
| 5 | 2절의 4번 |
| 6 | 빈 방에서는 반경 안의 모든 칸이 보인다. 벽 뒤의 칸은 보이지 않는다 |
| 7 | 막힌 칸 둘 사이의 대각선 틈으로 보이지 않는다 |
| 8 | 건물 가장자리에서 건물 밖을 읽지 않는다 |
| 9 | `reveal`이 이미 드러난 칸을 고치지 않고, 돌려주는 좌표가 새로 `K_FREE`가 된 칸과 같다 |
| 10 | `ray_table(4)`와 `ray_table(8)`도 만들어지고 반경 안의 offset만 담는다 |

### `homing.py` (dev1)

| # | 시험 |
|---|---|
| 1 | 2절의 8번: 무작위로 칸을 드러내 가며 걸음마다 `HomeField.dist`가 전체 BFS와 같다 |
| 2 | 새 빈칸이 지름길을 만들면 이미 있던 칸의 거리가 줄어든다 |
| 3 | 출발점과 이어지지 않은 `K_FREE` 칸은 −1이다 |
| 4 | 새 빈칸이 −1이던 `K_FREE` 덩어리를 이으면 그 덩어리의 거리가 유한한 값으로 바뀐다 |

### `env.py` (dev1)

| # | 시험 |
|---|---|
| 1 | `observation_space`, `action_space`가 약속과 같고, reset과 step의 관측이 공간 안에 있다 (`observation_space.contains`). 같은 seed로 리셋하면 같은 관측이다. `gymnasium`의 `check_env`는 쓰지 않는다 (마스크를 모르고 막힌 행동을 넣는다) |
| 2 | 관측의 모양과 자료형이 약속과 같다. 건물 밖과 없는 층은 세 채널 모두 0이다. 채널 `3z + c`와 조각의 `(i, j)` 방향이 손으로 만든 지도와 맞는다 |
| 3 | 벡터 8개의 값이 손으로 계산한 값과 같다 (`fixture_building`) |
| 4 | 2절의 5, 6, 7, 9, 10, 11, 17번. 무작위 정책으로 여러 판을 굴리며 걸음마다 확인한다 |
| 5 | 착륙: 출발점에서만 가능하고, 보상이 `R_REVEAL × coverage0`이며, `success = True`다 |
| 6 | 배터리 소진: 출발점 밖에서 0이 되면 그 걸음에 끝나고 보상 합이 0이다 |
| 7 | 배터리 0으로 출발점에 닿으면 끝나지 않고 착륙만 가능하다 |
| 8 | 마스크가 막은 행동을 넣으면 `ValueError` |
| 9 | `truncated`는 늘 `False`이고, 한 판은 `battery0 + 1`번의 `step` 안에 끝난다 |
| 10 | `shield=True`면 어떤 정책으로 굴려도 반드시 돌아온다 (무작위 정책 100판) |
| 11 | `options`로 준 건물과 배터리가 그대로 쓰인다. 같은 seed로 리셋하면 같은 건물이 나온다 |
| 12 | `info`에 약속한 키가 reset과 모든 step에 있고, 8절 표의 값이다 |
| 13 | `StageSampler`가 `TRAIN_SEED_RANGE` 안의 seed와 `levels` 구간 안의 수준만 뽑고, `mix_prev`만큼 앞 단계를 섞는다. `info["stage"]`가 뽑힌 단계다. pickle할 수 있다 |
| 14 | `sensor_radius=4`, `height_max=8`로 만든 환경의 관측 모양과 보이는 범위가 그 값을 따른다. 건물이 `height_max`보다 높으면 `ValueError` |
| 15 | 생성기가 병합되기 전에는 위 시험을 시험용 건물을 돌려주는 sampler로 돌린다 |

### `ppo.py` (dev1)

| # | 시험 |
|---|---|
| 1 | `SmallCNN`이 약속한 관측 모양에서 동작한다 |
| 2 | 2,000 step 학습이 예외 없이 끝나고 체크포인트 0%와 100%, 학습 기록 CSV가 생긴다 (`slow`) |
| 3 | `load_policy`로 불러온 정책이 `rollout.run_episode`에서 한 판을 끝낸다. `shield=True` 환경에서도 막힌 행동을 내지 않는다 (마스크를 쓴다) |
| 4 | 커리큘럼: 가짜 판 결과를 넣었을 때 조건을 채우면 승급하고, 귀환 성공률만 높고 탐사율이 낮으면 승급하지 않는다. 창이 차기 전과 마지막 단계에서는 승급하지 않는다. 앞 단계 판(`info["stage"]`가 다름)은 세지 않는다 |
| 5 | 승급 뒤 표본의 약 20%가 이전 단계다 |

### `frontier.py` (dev2)

| # | 시험 |
|---|---|
| 1 | 경계 칸: 손으로 만든 본 지도에서 기대한 칸과 같고, `(z, y, x)` 사전순이다 |
| 2 | 2절의 12번: 단계 2 건물 20개(학습 seed 범위의 고정 seed) × 배터리 수준 0.25, 0.5, 1.0에서 다섯 방법 모두 `success`. 생성기가 병합되기 전에는 `fixture_building`과 `FakeEnv`로 돌린다. 2분 예산에 들지 않으면 건물 5개를 기본으로 두고 20개는 `slow`로 둔다 |
| 3 | 2절의 13번, 14번 |
| 4 | 배터리가 넉넉하면 `nearest`의 탐사율이 1.0이 되고 착륙한다 |
| 5 | 배터리가 0이면 바로 착륙한다 |
| 6 | 동점 규칙: 같은 거리의 경계가 둘일 때 `(z, y, x)`가 작은 쪽을 고른다. 최단 길의 첫 걸음이 둘일 때 방향 번호가 작은 쪽을 낸다 |
| 7 | `gain`, `gainlos`의 점수가 손으로 센 값과 같다 (반경 공, 가림) |
| 8 | `oracle`은 `needs_truth`가 있고, 첫 걸음을 실제 지도로 고르며, 작은 건물에서 `nearest`보다 탐사율이 낮지 않다 (낮으면 실패가 아니라 경고로 남긴다) |
| 9 | `random`은 같은 seed면 같은 판이고, 마스크가 막은 방향이나 `H = −1`인 이웃을 고르지 않는다 |
| 10 | `bfs_distances3`가 아닌 구현으로 `P`를 구하면 그 값이 `bfs_distances3`와 같다 |

### `evaluate.py` (dev2)

| # | 시험 |
|---|---|
| 1 | 지정 문자열 해석: 정책, 건물, 묶음, 배터리의 모든 형식과 틀린 형식의 예외 |
| 2 | `evaluate`가 seed마다(`reps`면 rep마다) 한 줄을 내고, 줄의 값이 `EpisodeTrace`와 맞는다. `random`의 rep번째 판이 `seed × 1000 + rep`의 정책과 같다. `name=None`이면 `record_name`의 이름으로 저장된다 |
| 3 | `save_records` → `load_records`가 같은 기록을 낸다 |
| 4 | `summarize`: 키가 `SUMMARY_KEYS`이고, 손으로 만든 기록에서 값이 기대한 값이다. 돌아온 판이 없으면 돌아온 판만의 값이 `None`이다 |
| 5 | `sign_test_p`가 알려진 값과 같다 (예: 양 8, 음 2 → 0.109. `(0, 0)` → 1.0) |
| 6 | `paired_verdict`의 네 판정이 각각 나오는 기록을 만들어 확인한다. `mean_diff ≥ min_diff`이고 p가 작아도 `n_pos ≤ n_neg`면 `supported`가 아니다. 키가 `VERDICT_KEYS`이고 `diffs`가 seed 순서다 |
| 7 | 짝이 맞지 않는 기록(seed 집합, family, level, 반경이 다름, `rep ≠ 0`)을 주면 `ValueError` |

### `render.py`, `record.py`, `plots.py`, `viewer.py` (dev3)

| # | 시험 |
|---|---|
| 1 | `draw_top`, `draw_layers`가 화면 없이 `(h, w, 3) uint8`을 낸다. `draw_top`의 크기가 `building.size`와 `cell_px`로만 정해진다 |
| 2 | 다 모르는 기둥, 다 드러난 빈칸 기둥, 다 드러난 막힘 기둥의 색이 서로 다르다 (13절의 식) |
| 3 | `known_at(trace, t)`가 `t`가 늘수록 드러난 칸이 줄지 않고, 마지막 걸음에서 판 끝의 지도와 같다 (`FakeEnv`로 굴린 trace의 `reveal_step`과 실제 지도에서 만든 지도) |
| 4 | `trace_frames`의 프레임 수가 걸음 수 + 1이다 |
| 5 | `write_gif`가 파일을 만들고 다시 읽으면 프레임 수가 맞다 |
| 6 | `plots`의 함수들이 손으로 만든 기록에서 예외 없이 `Figure`를 돌려주고, 저장하면 파일이 생긴다 |
| 7 | `build_payload`가 JSON으로 바뀌고, 걸음 수와 드론 칸의 수가 `EpisodeTrace`와 맞다 |
| 8 | `side_by_side`가 길이가 다른 두 trace에서 긴 쪽의 프레임 수를 내고, 프레임 크기가 모두 같다 |

## 4. 완료의 정의

작업 하나는 아래를 모두 채워야 끝난 것이다.

1. 지시문에 적힌 서명과 `02-contracts.md`의 약속을 그대로 따른다.
2. 이 문서의 해당 시험이 있고 통과한다.
3. `uv run pytest -q` 전체가 통과한다.
4. 소유 파일만 바꿨다.
5. 숫자를 코드에 직접 쓰지 않았다.
6. 병합 요청을 보고 형식대로 보냈다.

측정 작업(`EXP-01`, `EXP-02`, `EXP-03`)은 여기에 더해:

7. 결과 CSV가 `exp_dir(name)`에 있다. 설계 문서 9절에 적은 파일 이름과 열을 따른다.
8. 어느 기계에서, 어느 seed 묶음으로, 어느 커밋에서 쟀는지를 보고에 적었다.
9. 실험 설계 문서의 10절 표에서 어느 줄에 해당하는지를 보고에 적었다. 판단과 다음 행동은 조율 세션이 사용자와 정한다.
