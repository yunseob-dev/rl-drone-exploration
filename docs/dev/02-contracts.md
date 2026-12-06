# 공통 약속

세션들이 서로 맞물리게 하는 약속이다. 코드로는 `src/drone_rl/contract.py`와 `src/drone_rl/rollout.py`에 있고, 둘 다 조율 세션이 쓴다. 이 문서와 코드가 다르면 조율 세션에 알린다.

- 정의의 이유는 `docs/research/00.Background/`에 있다. 여기는 약속만 적는다.
- **확정**은 바꾸려면 `00-rules.md`의 "약속을 바꾸는 절차"를 거친다. **초안**은 측정 뒤 조율 세션이 값을 확정한다. 초안이어도 이름과 뜻은 확정이다.

## 1. 좌표와 격자 — 확정

| # | 항목 | 약속 |
|---|---|---|
| 1 | 실제 지도 | `np.ndarray (D, H, W) uint8`. `FREE = 0`, `WALL = 1` (`core`의 값). H = W = `size`, D = `height` |
| 2 | 좌표 | `Cell3 = (z, y, x)` 튜플. z = 0이 바닥 |
| 3 | 방향 | `DIRS3`: `0 (y−1), 1 (y+1), 2 (x−1), 3 (x+1), 4 위 (z+1), 5 아래 (z−1)` (`core3d`의 값) |
| 4 | 드론이 본 지도 | `np.ndarray (D, H, W) uint8`. `K_UNKNOWN = 0`, `K_FREE = 1`, `K_BLOCKED = 2` |
| 5 | 드러난 걸음 | `np.ndarray (D, H, W) int32`. 그 칸이 처음 드러난 걸음 수. 출발 직후는 0, 아직 모르면 −1 |

- **실제 지도와 드론이 본 지도는 값의 뜻이 다르다.** 실제 지도에서 0은 빈칸, 본 지도에서 0은 모름이다. 두 배열을 섞어 쓰지 않는다. 본 지도를 길 찾기에 넘길 때는 `passable(known)`으로 바꾼다 (4절).
- 기하 함수(`neighbor`, `in_bounds`, `is_free`, `manhattan`)는 `core3d`의 것을 `contract`가 다시 내보낸다. 세션은 `contract`에서 가져온다.
- **`is_free`는 실제 지도에만 쓴다.** `== FREE(0)`로 검사하므로 본 지도에 쓰면 모름 칸이 빈칸으로 나온다. 본 지도에서는 `known == K_FREE`로 검사한다.
- 좌표를 함수에 넘길 때는 int 튜플로 넘긴다. `np.ndarray`의 행을 그대로 넘기면 `bfs_distances3`가 `ValueError`를 낸다.

## 2. 상수

| 상수 | 값 | 상태 | 뜻 |
|---|---|---|---|
| `N_MOVES` | 6 | 확정 | 이동 행동 수. 행동 0~5는 `DIRS3`와 같은 번호 |
| `A_LAND` | 6 | 확정 | 착륙 행동의 번호 |
| `N_ACTIONS` | 7 | 확정 | 행동 수 |
| `VIEW` | 21 | 확정 | 지도 조각의 수평 크기. 드론이 가운데(10, 10) |
| `VEC_DIM` | 8 | 확정 | 벡터 관측의 길이 |
| `SIZE_MAX` | 32 | 초안 | 가장 큰 건물의 한 변. 정규화에 쓴다 |
| `HEIGHT_MAX` | 6 | **확정** (`EXP-01`, [[17.keep-3d-definition-after-exp01]]) | 가장 높은 건물의 높이. 관측의 층 수를 정한다 |
| `MAP_CHANNELS` | `3 × HEIGHT_MAX` | — | 지도 조각의 채널 수 |
| `SENSOR_RADIUS` | 6 | 초안 (`EXP-02`에서 확정) | 센서 반경 (유클리드, 칸) |
| `LINTEL_DEPTH` | 2 | **확정** (`EXP-01`) | 문 위 벽이 천장에서 내려오는 칸 수. 0이면 문 위 벽이 없다 |
| `BEAM_DEPTH` | 2 | **확정** (`EXP-01`) | 보가 천장에서 내려오는 칸 수. 선반은 그 아래 층을 막는다 (6절) |
| `BATTERY_NORM` | 1024.0 | **확정** (4-1, [[18.task-4-1-tight-levels-and-criteria]]) | 배터리와 귀환 거리를 나누는 값 |
| `C_BATTERY` | 0.6247 | **확정** (`EXP-02` 2-4a, 2026-12-01: `stage4` `pre` 200개의 중앙값, 사분위 0.568~0.682) | 기준 배터리 = `C_BATTERY` × 갈 수 있는 바닥 칸 수 |
| `R_REVEAL` | 10.0 | 초안 | 탐사 보상의 크기. 한 판의 합이 `R_REVEAL` × 탐사율 |
| `PROMOTE_RETURN_RATE` | 0.8 | 초안 | 승급에 필요한 최근 100판 귀환 성공률 |
| `PROMOTE_COVERAGE` | `{1: 0.700, 2: 0.662, 3: 0.685}` | 4-1에서 정함 (학습 시험에서 조정할 수 있다) | 승급에 필요한 최근 100판 유효 탐사율 평균. 단계별. 값 = 그 단계 학습 배터리 구간에서 잰 `nearest` 유효 탐사율 평균 × 0.7 (`EXP-02`, `problem-scope`의 "커리큘럼") |
| `PROMOTE_WINDOW` | 100 | 확정 | 승급 판정에 보는 판 수 |
| `MIX_PREV` | 0.2 | 확정 | 승급 뒤 **바로 앞 단계 하나**를 섞는 비율. 판마다 이 확률로 앞 단계에서, 나머지는 현재 단계에서 뽑는다 |
| `CHECKPOINT_PCTS` | `(0, 25, 50, 100)` | 확정 | 체크포인트를 남기는 시점 (계획한 학습량의 %) |

- `HEIGHT_MAX`, `VIEW`, `VEC_DIM`은 관측 모양을 정한다. **본 학습을 시작한 뒤에는 바꾸지 않는다.**
- `SENSOR_RADIUS`와 건물 생성기 인자는 건물과 탐사율을 바꾼다. **`EXP-02`가 끝난 뒤에는 바꾸지 않는다.**
- 측정(`EXP-01`, `EXP-02`)은 상수를 고치지 않고 환경과 정책의 인자 `sensor_radius`, `height_max`로 다른 값을 잰다 (8절, 10절, 11절). 학습과 가설 판정은 인자를 주지 않는다.
- 그 밖의 상수: `FAIL_BATTERY_OUT = "battery_out"`, `METHODS = ("random", "nearest", "gain", "gainlos", "oracle", "ppo", "ppo+shield")`, `SEED_SETS`(아래 지정 문자열 → seed 묶음). 같은 뜻의 문자열을 모듈에 다시 쓰지 않는다.

### seed 묶음 — 확정

| 이름 | 범위 | 지정 문자열 | 쓰임 |
|---|---|---|---|
| `TRAIN_SEED_RANGE` | `(0, 1_000_000)`, 끝은 빠진다 (0 ~ 999,999) | — | 학습. `rng.integers(*TRAIN_SEED_RANGE)`로 뽑는다 |
| `EVAL_SEEDS` | 1,000,000 ~ 1,000,049 | `eval` | 최종 성적. 한 번만 잰다 |
| `VAL_SEEDS` | 2,000,000 ~ 2,000,049 | `val` | 설정과 체크포인트를 고를 때만 |
| `HYP_SEEDS` | 3,000,000 ~ 3,000,199 | `hyp` | 가설 판정. 한 번만 잰다 |
| `HYP_SEEDS_EXTRA` | 3,000,200 ~ 3,000,999 | `hypx` | 판정이 보류될 때만 한 번 |
| `PRE_SEEDS` | 4,000,000 ~ 4,000,199 | `pre` | 착수 전 측정 (`EXP-01`, `EXP-02`) |

## 3. 자료형 (`contract.py`) — 확정

```python
@dataclass(frozen=True, eq=False)
class Building:
    grid: np.ndarray      # (D, H, W) uint8, FREE / WALL. 실제 지도
    start: Cell3          # 충전소. 빈칸이어야 한다
    seed: int
    params: dict          # 생성 인자와 아래 두 값이 반드시 들어 있다
    # params["n_reachable"]: 출발점에서 6방향으로 갈 수 있는 빈칸 수 (탐사율의 분모)
    # params["floor_cells"]: 갈 수 있는 빈칸이 하나라도 있는 (y, x) 기둥 수 (기준 배터리의 바탕)

    size: int             # property, grid.shape[1]
    height: int           # property, grid.shape[0]
    n_reachable: int      # property, params["n_reachable"]
    floor_cells: int      # property, params["floor_cells"]


@dataclass(frozen=True, eq=False)
class ExploreState:       # env.state()가 돌려준다. 실제 지도는 들어 있지 않다
    known: np.ndarray       # (D, H, W) uint8, K_UNKNOWN / K_FREE / K_BLOCKED
    reveal_step: np.ndarray # (D, H, W) int32, 처음 드러난 걸음. 모르면 -1
    dist_home: np.ndarray   # (D, H, W) int32, 본 빈칸만 지나 출발점까지의 걸음 수. 못 가면 -1
    pos: Cell3
    start: Cell3
    battery: int            # 남은 배터리
    battery0: int           # 처음 배터리
    steps: int              # 지금까지 이동한 걸음 수


Policy = Callable[[dict, np.ndarray, ExploreState], int]   # policy(obs, mask, state) -> action


@dataclass
class EpisodeTrace:       # rollout.run_episode / rollout.replay가 돌려준다
    building: Building
    battery0: int
    actions: list[int]
    cells: list[Cell3]        # 드론이 있던 칸. 출발점부터, 길이 = 이동 걸음 수 + 1
    rewards: list[float]      # 행동마다
    coverage: list[float]     # 걸음마다의 탐사율. [0]은 출발 직후
    battery: list[int]        # 걸음마다의 남은 배터리. [0]은 battery0
    dist_home: list[int]      # 걸음마다의 귀환 거리. [0]은 0
    reveal_step: np.ndarray   # 판이 끝났을 때의 배열 (1절 5번)
    success: bool
    fail_reason: str | None   # None | "battery_out"
    decide_ms: float          # 정책 판단 시간의 합


@dataclass
class EpisodeRecord:      # 평가 기록 CSV의 한 줄
    method: str               # METHODS 가운데 하나
    run: str                  # 학습 run 이름. 규칙 기반 방법은 method와 같다
    pct: int | None           # 체크포인트 %. ppo와 ppo+shield만. 규칙 기반 방법은 None
    family: str               # "stage4" 같은 건물 묶음
    seed: int
    size: int
    height: int
    level: float | None       # 배터리 수준 (기준 배터리의 배수). 절대값으로 줬으면 None
    battery0: int
    rep: int                  # 같은 건물을 여러 번 굴릴 때의 번호. 한 번만 굴리면 0
    sensor_radius: int        # 그 판의 센서 반경. 측정에서 바꾸지 않았으면 SENSOR_RADIUS
    success: bool
    fail_reason: str | None
    steps: int                # 이동 걸음 수
    coverage: float           # 판이 끝났을 때의 탐사율
    eff_coverage: float       # success면 coverage, 아니면 0.0
    battery_left: int
    n_reachable: int
    floor_cells: int
    home_dist_end: int        # 판이 끝났을 때의 귀환 거리
    returning_at_end: bool | None   # 실패한 판만: dist_home[-1] < dist_home[max(0, len - 6)]. 성공한 판은 None
    neg_margin_step: int | None     # 귀환 여유(배터리 − 귀환 거리)가 처음 음수가 된 걸음. 없으면 None. 귀환 거리는 환경의 dist_home(본 지도)이라, 실제 지도로 귀환을 판단하는 oracle은 돌아와도 None이 아닐 수 있다
    mean_z: float             # 머문 높이의 평균. 출발 칸을 포함한 trace.cells 전체의 z 평균
    decide_ms: float
    actions: list[int]        # CSV에는 JSON 문자열로. 장면은 이것을 다시 굴려 만든다
```

- `EpisodeRecord.to_row()` / `from_row(row)`가 CSV 한 줄과 오간다. `EVAL_RECORD_COLUMNS`가 열 순서이고, 위 정의의 순서와 같다. CSV에서 `None`은 빈 칸, bool은 `True` / `False`, `actions`는 JSON 문자열이다.
- **열을 더하거나 빼려면 조율 세션에 요청한다.** dev2가 쓰고 dev3이 읽는다.
- 건물은 `finish_building(grid, start, seed, params) -> Building`으로만 만든다. 이 함수가 출발점이 빈칸인지 확인하고 `n_reachable`과 `floor_cells`를 채운다. 생성기와 시험용 건물이 같은 함수를 쓴다.
- `finish_building`은 격자가 `(D, H, W)`이고 H = W이며 값이 `FREE` / `WALL`뿐인지 확인한다. 만든 격자는 읽기 전용이다.
- 시험용 건물: `fixture_building()` (8×8×4, 선반 하나, 책상 하나, 문 위 벽이 있는 문 하나. 갈 수 있는 빈칸 217개, 바닥 칸 57개)와 `parse_building(layers, seed=-1)`. `layers[z]`(z = 0이 바닥)는 문자열 줄의 목록이고 `#` 벽, `.` 빈칸, `S` 출발점이다. `S`는 전체에서 하나다. 생성기가 병합되기 전에는 이것으로 개발하고 시험한다.
- 가짜 환경: `drone_rl.fake_env.FakeEnv`(조율 세션). 8절의 약속을 따르되 센서가 드론 칸과 이웃 6칸만 본다. 환경이 병합되기 전에 `rollout`, 규칙 기반 탐사, 장면 시험에 쓴다. 학습에는 쓰지 않는다.

### 학습 기록 CSV — 확정

`TRAIN_LOG_COLUMNS = ("global_step", "episodes", "curriculum_stage", "size", "height", "return_rate", "eff_coverage_mean", "coverage_mean", "ep_len_mean", "ep_reward_mean", "fps")`

- `return_rate`, `eff_coverage_mean`, `coverage_mean`, `ep_len_mean`, `ep_reward_mean`은 현재 단계의 최근 `PROMOTE_WINDOW`판(`info["stage"]`가 현재 단계인 판)의 평균이다. 창이 차기 전에는 있는 판의 평균이고, 판이 없으면 빈 칸이다.
- `episodes`는 학습을 시작한 뒤 끝난 판의 수(모든 단계), `fps`는 `global_step ÷ 학습을 시작한 뒤 흐른 초`다. 한 줄은 수집(`n_steps`)이 한 번 끝날 때마다 쓴다.

## 4. 함수 (`contract.py`) — 확정

| 함수 | 뜻 |
|---|---|
| `passable(known) -> np.ndarray` | 본 지도를 길 찾기용 격자로 바꾼다. `K_FREE`는 `FREE`, 나머지는 `WALL` |
| `battery_ref(building) -> int` | 기준 배터리. `max(1, round(C_BATTERY × building.floor_cells))` |
| `battery_for(building, level) -> int` | `max(1, round(level × battery_ref(building)))` |
| `finish_building(grid, start, seed, params) -> Building` | 3절 |
| `fixture_building() -> Building`, `parse_building(layers, seed=-1) -> Building` | 3절 |
| `stage(k) -> dict` | 7절의 단계 정의 |
| `checkpoint_path(run, pct)`, `train_log_path(run)`, `eval_records_path(name)`, `exp_dir(name)`, `scene_dir(name)` | 9절 |
| `record_name(method, run, family, seedset, battery, *, pct=None, sensor_radius=None) -> str` | 평가 기록 이름 (9절) |
| `SUMMARY_KEYS`, `VERDICT_KEYS` | `summarize`와 `paired_verdict`가 돌려주는 dict의 키 (11절) |

- 걸음 수(최단 거리)는 **`mapgen3d.bfs_distances3(passable(known), src)`** 가 기준이다. 이미 있는 함수다. 못 가는 칸은 −1이다. 파이썬 반복문이라 32×32×6에서 한 번에 약 8ms가 걸린다 (이 저장소의 검토에서 잰 값, 맥북 아님). **같은 값을 내면 다른 구현을 써도 된다** (numpy BFS, `homing.dist_field`). 시험은 이 함수와 비교한다.
- 귀환 거리 (`homing.py`, dev1): `dist_field(known, src) -> np.ndarray`는 위 기준과 같은 값을 낸다. `HomeField`는 `reset(known, start)`, `update(known, new_free_cells)`, 속성 `dist`를 갖고, 지도가 바뀐 걸음에서만 고친다. 걸음마다 `dist`가 기준과 같아야 한다.
  - `new_free_cells`는 이번 걸음에 새로 `K_FREE`가 된 칸의 `(M, 3)` int 배열이다 (`sensor.reveal`이 돌려준다).
  - 거리를 고칠 때 −1은 무한대로 다룬다. 보이는 빈칸은 실제 지도에서는 드론과 이어지지만, 이어 주는 칸이 아직 안 보였으면 본 칸끼리는 끊겨 있다. 그래서 거리가 −1인 `K_FREE` 칸 덩어리가 생기고, 새 빈칸이 그 덩어리를 이으면 새 칸이 아닌 칸의 거리도 −1에서 유한한 값으로 바뀐다.

## 5. 센서 (`sensor.py`, dev1) — 규칙은 확정, 반경은 초안

**보이는 조건**: 드론 칸 p에서 대상 칸 t가 보인다 ⟺ 두 칸의 **중심을 잇는 선분에 닿는 모든 칸**(p와 t는 빼고)이 실제 지도에서 빈칸이다.

- "닿는다"는 칸의 닫힌 정육면체(면, 모서리, 꼭짓점 포함)와 선분이 만난다는 뜻이다. 선분이 두 칸의 모서리를 정확히 지나면 그 모서리에 맞닿은 칸이 모두 빈칸이어야 한다. 그 가운데 **하나만 막혀도 보이지 않는다.** 그래서 막힌 칸 둘 사이의 대각선 틈으로는 보이지 않는다.
- 대상은 p에서 유클리드 거리 R 이하인 칸이다 (`dz² + dy² + dx² ≤ R²`). R은 `SENSOR_RADIUS`이고, 측정에서만 환경의 `sensor_radius` 인자로 바꾼다. 건물 밖은 대상이 아니다.
- 보이는 칸이 빈칸이면 `K_FREE`, 막힌 칸이면 `K_BLOCKED`가 된다. 드론이 있는 칸은 늘 보인다.
- 한 번 드러난 칸은 바뀌지 않는다.

| 함수 | 뜻 |
|---|---|
| `blockers(offset) -> list[Cell3]` | 원점에서 `offset`까지의 선분에 닿는 칸의 offset 목록 (양 끝 제외). `(dz, dy, dx)` 사전순으로 돌려준다. 정수(또는 분수) 계산으로 정확히 구한다. 시험의 기준 정의다 |
| `ray_table(radius=SENSOR_RADIUS) -> RayTable` | 반경 안의 모든 offset과 그 `blockers`를 미리 계산한 표. 반경마다 한 번만 만든다 |
| `visible(grid, pos, table) -> np.ndarray` | `grid`(`FREE` / `WALL` 격자)에서 `pos`에 섰을 때 보이는 칸들의 `(M, 3)` int 좌표 (`pos` 포함, 건물 안만) |
| `reveal(grid, known, reveal_step, pos, step, table) -> np.ndarray` | `known`과 `reveal_step`을 제자리에서 고친다. 새로 `K_FREE`가 된 칸의 `(M, 3)` int 좌표를 돌려준다. 그 수가 `n`이다 |

`RayTable` (frozen dataclass, 모든 배열은 읽기 전용):

| 필드 | 모양 | 뜻 |
|---|---|---|
| `radius` | int | 반경 |
| `offsets` | `(N, 3) int32` | `dz² + dy² + dx² ≤ radius²`인 모든 offset. 원점 `(0, 0, 0)` 포함, `(dz, dy, dx)` 사전순. 반경 6이면 N = 925 |
| `pair_target` | `(Q,) int32` | 쌍마다 대상 offset의 번호 (`offsets`의 행 번호) |
| `pair_blocker` | `(Q, 3) int32` | 쌍마다 가리는 칸의 offset. 대상의 `blockers` 하나가 한 쌍이다. 반경 6이면 Q = 6,978 |

- 규칙 기반 탐사(dev2)는 `ray_table`과 `visible`을 써도 된다. `gainlos`는 표로, `oracle`은 `visible`로 계산한다 (10절). 시선 계산을 `frontier.py` 안에 다시 구현하지 않는다.

기준 정의의 예 (offset은 `(dz, dy, dx)`):

| offset | `blockers` |
|---|---|
| `(0, 0, 1)` | 없음 |
| `(0, 0, 2)` | `(0, 0, 1)` |
| `(0, 1, 1)` | `(0, 0, 1)`, `(0, 1, 0)` |
| `(0, 1, 2)` | `(0, 0, 1)`, `(0, 1, 1)` |
| `(1, 1, 1)` | `(0, 0, 1)`, `(0, 1, 0)`, `(0, 1, 1)`, `(1, 0, 0)`, `(1, 0, 1)`, `(1, 1, 0)` |

- 이 규칙에서 **보이는 빈칸은 반드시 드론 칸과 실제 지도의 빈칸을 거쳐 6방향으로 이어져 있다.** 그래서 드러난 빈칸은 모두 갈 수 있는 빈칸이고, 탐사율이 1을 넘지 않는다. 시험으로 확인한다 (`04-test-plan.md`). 본 칸만 거쳐서 이어지는 것은 아니다 (4절의 −1 덩어리).
- 인접한 6칸은 늘 보인다. 그래서 이동 마스크는 드론이 본 지도만으로 계산한 것과 같다.

## 6. 건물 생성기 (`building.py`, `mapgen.py`, dev1) — 확정 (`EXP-01` 뒤, 2026-12-01)

```python
mapgen.generate_with_doors(size, seed, **plan_args) -> tuple[Instance, np.ndarray]   # (평면, 문 칸 (H, W) bool)
building.generate(size, seed, *, height, furniture_density=0.12, mix=(0.4, 0.3, 0.3),
                  lintel_depth=LINTEL_DEPTH, **plan_args) -> Building
building.stage_building(k, seed) -> Building
```

만드는 순서:

1. **바닥 평면**은 `mapgen.generate(size, seed, **plan_args)`와 같은 평면이다. **문 칸은 `_cut_doors`가 뚫은 칸 가운데 기둥(`_place_pillars`)을 놓은 뒤에도 빈칸인 칸이다.** 기둥의 여백 검사가 격자 가장자리에서 잘려, 뚫은 칸 위에 기둥이 놓이는 평면이 있기 때문이다 (그래도 문이 통째로 막히지는 않는다). `generate_with_doors`는 그 칸을 함께 돌려준다. **기존 `generate`의 출력은 한 칸도 바뀌지 않는다.**
   - 뚫은 자리를 기록하려고 `_divide`와 `_cut_doors`에 기본값이 `None`인 기록 인자를 더해도 된다. 난수를 뽑는 순서와 횟수는 바꾸지 않는다. `_divide`를 복제하거나 monkeypatch하지 않는다.
2. 평면의 벽을 모든 높이에 세운다.
3. **문 위 벽**: 문 칸의 `z ≥ height − lintel_depth`를 막는다. 높이 6칸이면 문은 아래 4칸, 높이 4칸이면 아래 2칸이 뚫린다. `0 ≤ lintel_depth < height`가 아니면 `ValueError`. 0이면 문 위 벽이 없다 (`EXP-01`의 "없음" 조건).
4. **가구와 보**: 폭 1칸의 직선 막대를 놓는다. 종류는 `mix`의 비율(선반, 책상, 보)로 뽑는다.

   | 종류 | 막는 높이 | 높이 6칸일 때 | 높이 4칸일 때 |
   |---|---|---|---|
   | 선반 | `0 ≤ z < height − BEAM_DEPTH` | z = 0~3 | z = 0~1 |
   | 책상 | `z = 1` | z = 1 | z = 1 |
   | 보 | `z ≥ height − BEAM_DEPTH` | z = 4~5 | z = 2~3 |

   - **후보 칸**: 평면에서 빈칸이고, 출발점에서 갈 수 있고, 문 칸도, 문 칸과 4방향으로 맞닿은 칸(평면 위)도, 출발점 기둥도 아닌 `(y, x)`. 가구를 놓기 전에 한 번, `(y, x)` 사전순 목록으로 만든다.
   - **막대 하나** (가구 난수 `rng`에서 이 순서로 뽑는다): 자리 `cands[rng.integers(len(cands))]`, 방향 `rng.integers(2)`(0이면 x 방향, 1이면 y 방향), 종류 `rng.choice(3, p=mix)`(0 선반, 1 책상, 2 보).
   - **늘이기**: 뽑은 칸에서 시작해 음의 쪽(x − 1 또는 y − 1)부터 양쪽을 번갈아 한 칸씩 늘인다. 다음 칸이 건물 밖이거나, 평면의 벽이거나, 이미 놓인 막대의 발자국이거나, 후보 칸이 아니면 그쪽은 멈춘다. 한쪽이 멈추면 다른 쪽만 늘인다. 길이가 `size // 2`가 되거나 양쪽이 다 멈추면 끝난다.
   - **놓지 않는 막대**: 3칸보다 짧은 것, 기둥 하나를 통째로 막는 것, 갈 수 있는 빈 공간을 가르는 것. "가른다"는 놓은 뒤 출발점에서 갈 수 있는 빈칸 수가 (놓기 전 수 − 막대가 새로 막은 칸 수)보다 작아지는 것이다. 문 칸과 문 옆 칸은 후보가 아니므로 막대가 지나지 않는다. 그래서 가구가 문을 막지 않는다 ([[12.furniture-door-clearance]]).
   - **목표**: 발자국(막대가 차지한 `(y, x)` 수, 겹치지 않는다)이 `round(furniture_density × 가구를 놓기 전의 floor_cells)`에 닿을 때까지 놓는다. 막대 뽑기는 목표의 50배까지 시도하고, 상한에 닿으면 그때까지 놓인 것으로 넘어간다.
   - **구현에서 정한 세부** (dev1, 2026-12-01 확인): 뽑은 자리가 이미 놓인 막대의 발자국이면 자리·방향·종류를 다 뽑은 뒤 그 막대를 버린다 (시도 1회로 센다). "출발점에서 갈 수 있는"은 평면(2D)에서 출발점과 이어진 칸이다 (문 위 벽은 위층만 막으므로 z = 0의 3D 연결과 같다). "가구를 놓기 전의 floor_cells"는 평면 + 문 위 벽 격자(가구 없음)에서 센다. "기둥을 통째로 막는 것"은 놓은 뒤 막대 칸의 기둥이 모두 벽이 되는지로 검사한다.
5. **출발점**: `(y, x)`는 평면의 시작 칸, `z = 0`이다. 4번의 후보 칸 계산에 쓰므로 4번보다 먼저 정해 둔다. 출발점이 문 칸 위에 놓이는 평면도 있다. 이때 출발점 기둥 위의 문 위 벽은 가구가 아니다.
6. `finish_building`으로 마무리한다. 갈 수 있는 빈칸이 50개보다 적으면 가구만 지우고 다시 뽑는다. 가구 난수는 이어서 쓴다(새로 만들지 않는다). 처음 한 번에 더해 다시 뽑기를 20번까지 하고, 그래도 안 되면 `RuntimeError`.

- 가구를 뽑는 난수는 평면의 난수와 따로 둔다 (`np.random.default_rng([seed, 7])`). **평면은 높이와 가구에 따라 달라지지 않는다.**
- 같은 `(size, seed, height, 인자)`면 항상 같은 건물이다. `params`에 모든 인자와 생성기 이름 `"generator": "floor-v1"`을 적는다. 평면 생성기의 이름(`mapgen`의 `"rdiv-v1"`)은 `params["plan_generator"]`에 따로 적는다. 들어가는 키: `size`, `height`, `furniture_density`, `mix`, `lintel_depth`, `beam_depth`, 평면 인자(`doors_per_wall`, `min_room`, `door_width`, `obstacle_density`, `min_start_goal_dist`), `generator`, `plan_generator`, `n_reachable`, `floor_cells`.
- 3·4단계의 seed s 건물은 같은 건물이다 (7절).
- **`EXP-01`에서 인자를 확정한 뒤에는 생성기를 고치지 않는다.** 평가 건물의 해시를 시험으로 고정한다.

## 7. 단계 (`contract.STAGES`) — 이름, 번호, 건물 인자는 확정. 배터리 구간(`levels`)은 초안

원소는 `{"stage", "name", "size", "height", "gen", "levels"}`다. `levels`는 배터리 수준을 뽑는 구간 `(낮은 값, 높은 값)`이다.

| 단계 | 이름 | 크기 | `gen` (평면 인자 + 가구) | `levels` |
|---|---|---|---|---|
| 1 | open16 | 16×16×4 | 문 2, 방 최소 16, 기둥 0.03, 가구 0.06 | (1.5, 1.5) |
| 2 | rooms16 | 16×16×4 | 문 3, 방 최소 7, 기둥 0.02, 가구 0.12 | (0.5, 1.5) |
| 3 | rooms32 | 32×32×6 | 문 2, 방 최소 9, 기둥 0.02, 가구 0.12 | (1.0, 1.5) |
| 4 | rooms32_tight | 32×32×6 | 3단계와 같다 | (0.25, 1.0) |

- 평면 인자는 배관 프로젝트의 1·2·3단계와 같다.
- 단계의 건물은 `building.stage_building(k, seed)`로만 만든다. 학습, 평가, 장면이 모두 이것을 쓴다.
- 학습용 표본: `env.StageSampler(k, mix_prev=0.0)`. 호출하면 `sampler(rng) -> (Building, battery, stage)`. pickle할 수 있는 클래스다 (`SubprocVecEnv`).
  - `rng`에서 이 순서로 뽑는다: `k > 1`이고 `rng.random() < mix_prev`이면 단계 `k − 1`, 아니면 단계 `k` → seed `rng.integers(*TRAIN_SEED_RANGE)` → 수준 `rng.uniform(낮은 값, 높은 값)` (두 값이 같으면 그 값, 이때도 `uniform`을 부른다) → `battery_for(building, 수준)`.
  - `stage`는 실제로 뽑힌 단계다. 환경이 `info["stage"]`로 내보낸다.
- 단계별 측정 배터리: 관문 3·4, 체크포인트 고르기, `PROMOTE_COVERAGE`의 근거 측정은 그 단계 `levels` 구간의 **낮은 값, 가운데 값, 높은 값** 세 수준(같으면 하나)에서 각각 재고 평균한다 ([[11.pre-fixed-measurement-rules]]). 예: 2단계 `L0.5`, `L1.0`, `L1.5`, 4단계 `L0.25`, `L0.625`, `L1.0`.
- 단계를 더하면 5번부터 붙인다. 있는 번호의 뜻은 바꾸지 않는다.

## 8. 환경 `DroneExploreEnv` (`env.py`, dev1) — 확정 (상수 값만 초안)

```python
class DroneExploreEnv(gymnasium.Env):
    def __init__(self, sampler=None, *, shield: bool = False, sensor_radius: int | None = None,
                 height_max: int | None = None, landing_bonus: float = 0.0, outage_keep: float = 0.0): ...
    def reset(self, *, seed=None, options=None) -> tuple[dict, dict]: ...
    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]: ...
    def action_masks(self) -> np.ndarray: ...     # (N_ACTIONS,) bool
    def state(self) -> ExploreState: ...
    def set_stage(self, k: int, mix_prev: float = MIX_PREV) -> None: ...   # 다음 reset부터 StageSampler(k, mix_prev)
```

- `sensor_radius`, `height_max`: `None`이면 `SENSOR_RADIUS`, `HEIGHT_MAX`. **측정(`EXP-01`, `EXP-02`)에서만 준다** ([[10.measurement-overrides]]). `height_max`는 관측의 층 수(`3 × height_max` 채널)와 vec[1], vec[6]의 분모를 정한다. 건물 높이가 `height_max`보다 크면 `reset`이 `ValueError`를 낸다.
- `landing_bonus`, `outage_keep`: **학습용 보상 변형** (결정 22). 착륙 보상 = `R_REVEAL × coverage0 + landing_bonus`, 소진 걸음 보상 = `r − (1 − outage_keep) × 누적`. 기본값이면 아래 step 순서의 정의와 비트 단위로 같다. **관문과 판정의 측정은 늘 기본값으로 한다.**
- `set_stage`는 커리큘럼 콜백이 `VecEnv.env_method("set_stage", k, MIX_PREV)`로 부른다. 1단계에서는 섞지 않는다.

### reset

- `options={"building": Building, "battery": int}`이면 그대로 쓴다 (`stage`는 `options.get("stage")`, 없으면 `None`). 없으면 `sampler(self.np_random)`으로 뽑는다. `sampler`가 없으면 `StageSampler(2)`다. 생성기가 병합되기 전의 시험은 시험용 건물을 돌려주는 sampler를 넘긴다.
- 출발점에서 센서를 한 번 잰다. 이때 드러난 칸의 `reveal_step`은 0이다.

### step — 순서가 약속이다

1. 마스크가 막은 행동이면 `ValueError`.
2. **착륙**이면: `terminated = True`, `success = True`, 보상 = `R_REVEAL × (출발 직후의 탐사율)`. 끝.
3. **이동**이면: 칸을 옮기고, 배터리를 1 줄이고, 걸음 수를 1 늘린다.
4. 센서를 잰다 (`reveal`). 새로 드러난 빈칸의 좌표를 얻는다. 그 수가 `n`이다.
5. `n > 0`이면 귀환 거리(`dist_home`)를 그 좌표로 갱신한다 (`HomeField.update`).
6. 보상 = `R_REVEAL × n ÷ n_reachable`. 이 값을 누적한다.
7. 배터리가 0이고 출발점이 아니면: `terminated = True`, `success = False`, `fail_reason = "battery_out"`, **보상에서 누적값 전체를 뺀다** (이 걸음의 것 포함). 그 판의 보상 합은 0이 된다.
8. `truncated`는 늘 `False`다. 스텝 상한이 없다.

- **한 판의 보상 합**: 착륙하면 `R_REVEAL × 탐사율`, 배터리가 다 되면 0. 즉 `R_REVEAL × 유효 탐사율`이다. 시험으로 고정한다. 부동소수 오차가 있으므로 `pytest.approx(abs=1e-9)`로 비교한다.

### 마스크

- 이동 0~5: 옮겨 갈 칸이 건물 안이고 빈칸일 때만 가능.
- 착륙: 드론이 출발점에 있을 때만 가능.
- 배터리가 0이고 출발점에 있으면 착륙만 가능.
- `shield=True`면 이동에 조건을 하나 더한다: `battery − 1 ≥ dist_home[옮겨 갈 칸]`. 평가 때 "귀환을 보장한 정책"을 재는 데만 쓴다. **학습에는 쓰지 않는다.**
- 배터리가 0이면 이동은 모두 막힌다 (`shield`와 무관).
- **끝나지 않은 판에서는 모든 행동이 막힌 마스크가 나오지 않는다.** 시험으로 확인한다. 끝난 판(소진)의 마스크는 모두 거짓일 수 있다.
- 끝난 판에서 `step`을 부르면 `RuntimeError`다. `reset`을 먼저 부른다.

### 관측

- `observation_space = Dict({"map": Box(0, 1, (3 × height_max, VIEW, VIEW), uint8), "vec": Box(-inf, inf, (VEC_DIM,), float32)})`. `map`의 high를 1로 둔다. 255로 두면 SB3가 이미지로 보고, 채널 수가 21을 넘을 때 축을 바꿔 넣는다.
- `"map"`: `uint8 (3 × height_max, VIEW, VIEW)`. 기본은 `MAP_CHANNELS`. 채널 번호는 `3 × z + c`. `c`는 0 빈칸, 1 막힘, 2 모름. 조각의 `(i, j)`는 건물의 `(y, x) = (pos.y − 10 + i, pos.x − 10 + j)`다. **건물 밖과 건물에 없는 층(`z ≥ height`)은 세 채널 모두 0이다.**
- `"vec"`: `float32 (8,)`

  | 번호 | 값 |
  |---|---|
  | 0 | `battery ÷ BATTERY_NORM` |
  | 1 | `(start.z − pos.z) ÷ height_max` |
  | 2 | `(start.y − pos.y) ÷ SIZE_MAX` |
  | 3 | `(start.x − pos.x) ÷ SIZE_MAX` |
  | 4 | `dist_home[pos] ÷ BATTERY_NORM` |
  | 5 | `(battery − dist_home[pos]) ÷ BATTERY_NORM` |
  | 6 | `pos.z ÷ (height_max − 1)` |
  | 7 | 본 지도에서 모름이 아닌 칸의 비율 = `(known != K_UNKNOWN).sum() ÷ known.size` (그 건물의 D × H × W) |

  - vec[0], vec[4], vec[5]는 1을 넘거나 음수가 될 수 있다. 자르지 않는다.

### info (reset과 모든 step)

`"success": bool`, `"fail_reason": str | None`, `"coverage": float`, `"battery": int`, `"dist_home": int`, `"new_free": int`, `"steps": int`, `"stage": int | None`

| 때 | `success` | `fail_reason` | `new_free` |
|---|---|---|---|
| reset | `False` | `None` | 출발점에서 처음 드러난 빈칸 수 |
| 끝나지 않은 이동 | `False` | `None` | 이번 걸음에 드러난 빈칸 수 |
| 착륙 | `True` | `None` | 0 |
| 배터리 소진 | `False` | `"battery_out"` | 이번 걸음에 드러난 빈칸 수 |

- `stage`는 그 판의 건물이 뽑힌 단계다 (7절). `options`로 건물을 줬으면 `options.get("stage")`.

### 늘 성립해야 하는 것

- 드론이 있는 칸과 지나온 칸은 `K_FREE`다. 그래서 `dist_home[pos] ≥ 0`이다.
- `dist_home`은 `mapgen3d.bfs_distances3(passable(known), start)`와 같다.
- `reveal_step[c] ≥ 0` ⟺ `known[c] != K_UNKNOWN`이고, 그 값은 칸 c가 처음 드러난 걸음의 `steps`다.
- `known`에서 `K_FREE`인 칸은 실제 지도에서 `FREE`이고, `K_BLOCKED`인 칸은 `WALL`이다.
- 탐사율은 걸음마다 줄지 않고, 0 이상 1 이하다.

## 9. 정책과 한 판 굴리기 (`rollout.py`, 조율 세션) — 확정

```python
run_episode(env, policy, building, battery) -> EpisodeTrace
replay(env, building, battery, actions, *, expect=None) -> EpisodeTrace   # 기록된 행동을 그대로 다시 굴린다
random_policy(seed) -> Policy                                # 마스크 안에서 무작위. 시험용
```

- `replay`에 `expect=EpisodeRecord`를 주면 다시 굴린 판의 `success`, `fail_reason`, 걸음 수, 끝 탐사율(차이 1e-9 이하)을 그 기록과 대조하고, 다르면 `ValueError`를 낸다. 기록에서 장면을 만들 때는 늘 `expect`를 준다. 다르면 환경이나 생성기가 바뀐 것이다.
- **`random_policy`는 평가의 `random`(10절)이 아니다.** 귀환 규칙이 없어 돌아오지 못한다. `make_policy("random")`은 10절의 방법을 만든다.

- 정책은 모두 `policy(obs, mask, state) -> int` 형태다. 평가와 녹화 코드는 SB3를 직접 import하지 않는다.
- **실제 지도가 필요한 정책**(지도를 아는 탐욕 탐사)은 `needs_truth = True` 속성과 `begin(building)` 메서드를 갖는다. `run_episode`는 그런 정책에만 판의 시작에 `begin`을 부른다. 다른 정책에는 실제 지도가 전달되지 않는다.
- 정책은 판 사이에 상태를 들고 가지 않는다. 무작위 정책의 난수는 만들 때 준 seed에서만 나온다.

### 이름과 지정 문자열

| 종류 | 형식 | 예 |
|---|---|---|
| 정책 | `random` \| `nearest` \| `gain` \| `gainlos` \| `oracle` \| `ppo:<run>:<pct>` \| `ppo+shield:<run>:<pct>` | `ppo:ppo_curr_32:100` |
| 건물 하나 | `fixture` \| `stage<k>:<seed>` | `stage4:3000000` |
| 건물 묶음 | `stage<k>` + seed 묶음(`eval`, `val`, `hyp`, `hypx`, `pre`) | `stage4`, `hyp` |
| 배터리 | `L<수준>` (기준 배터리의 배수) \| `B<걸음 수>` | `L0.25`, `B120` |
| 학습 run | `ppo_<설명>_<size>` | `ppo_smoke_16`, `ppo_curr_32` |
| 평가 기록 | `<run 또는 방법>[_shield][_p<pct 3자리>]_<묶음>_<seed 묶음>_<배터리>[_r<반경>]`. 배터리는 `L<수준 × 1000, 4자리>` 또는 `B<걸음 수>`. 반경은 `SENSOR_RADIUS`가 아닐 때만 | `nearest_stage4_hyp_L0250`, `ppo_curr_32_p100_stage4_hyp_L0250`, `ppo_curr_32_shield_p100_stage4_hyp_L0250`, `gain_stage4_pre_L0125_r4` |

- 평가 기록 이름은 **`contract.record_name(method, run, family, seedset, battery, *, pct=None, sensor_radius=None)`로만 만든다.** dev2가 쓰고 dev3이 읽는다.
- 건물을 지정 문자열 없이 만들어야 하는 측정(`EXP-01`의 밀도, 문 위 벽 조건)은 `building.generate`를 직접 부른다.
- 해석기는 `drone_rl.evaluate`에 하나만 둔다. 장면 스크립트도 이것을 쓴다.

  | 함수 | 돌려주는 것 |
  |---|---|
  | `make_policy(spec, seed=0, *, sensor_radius=None) -> Policy` | 정책. `random`만 `seed`를 쓴다. `ppo:`는 `ppo.load_policy`를 함수 안에서 늦게 import한다 |
  | `parse_building_spec(spec) -> Building` | 건물 하나 (`contract.parse_building(layers)`와 이름이 겹치지 않게 했다) |
  | `buildings(family, seedset) -> list[Building]` | 묶음의 건물을 seed가 작은 순서로 |
  | `parse_battery(spec, building) -> tuple[int, float \| None]` | `(battery, level)`. `B` 지정이면 level은 `None`. `L`은 양수만(`L0`은 `ValueError`), `B0`은 된다 |

### 경로

| 함수 | 경로 |
|---|---|
| `OUTPUT_ROOT` | 환경 변수 `DRONE_RL_OUTPUT`, 없으면 저장소 뿌리의 `outputs/` (git으로 추적한다, `00-rules.md`의 "산출물") |
| `checkpoint_path(run, pct)` | `OUTPUT_ROOT/checkpoints/<run>/ckpt_p<pct 3자리>.zip` |
| `train_log_path(run)` | `OUTPUT_ROOT/logs/<run>/train.csv` |
| `eval_records_path(name)` | `OUTPUT_ROOT/eval/<name>/records.csv` |
| `exp_dir(name)` | `OUTPUT_ROOT/exp/<name>/` (예: `exp01_env-speed-and-3d-check`) |
| `scene_dir(name)` | `OUTPUT_ROOT/scenes/<name>/` |

- 실험 결과 파일은 `exp_dir(name)` 아래에 둔다. 실험 설계 문서의 "산출물 경로"도 이 경로다 (`outputs/exp/exp0N_…/`).
- `outputs/` 아래는 모두 git으로 추적한다 (`00-rules.md`의 "산출물").
- **재현 기록**: `write_run_meta(directory, **extra) -> Path`가 `directory/meta.json`을 쓴다 (`run_meta(**extra)`: `commit`, `branch`, `dirty`(코드만. `outputs/` 아래 추적 파일의 변경은 세지 않는다), `command`, `python`, `versions`, `machine`, `time_utc`와 `extra`). 쓰는 곳: `logs/<run>/`(학습, `extra`에 `train`의 인자와 seed), `exp_dir(name)`(측정), `eval/<name>/`(`evaluate`, `extra`에 지정 문자열들과 `reps`, `sensor_radius`), 장면 폴더(`extra`에 고른 규칙. `selection.json`과 따로).

## 10. 규칙 기반 탐사 (`frontier.py`, dev2) — 확정

아래 다섯 방법은 모두 `Policy`다. `make_policy`로 만든다.

**쓰는 값** (상태 `s`에서):

- `H = s.dist_home` (출발점에서 각 칸까지의 걸음 수)
- `P = bfs_distances3(passable(s.known), s.pos)` (드론에서 각 칸까지의 걸음 수. 4절대로 같은 값을 내는 다른 구현도 된다)
- `b = s.battery`

**공통 귀환 규칙**:

1. 방법마다 후보 칸을 고른다. 후보 `c`는 `P[c] ≥ 1`, `H[c] ≥ 0`이고 **`P[c] + H[c] ≤ b`** 여야 한다. 못 가는 칸(−1)은 후보가 아니다.
2. 후보가 없으면 귀환한다. 출발점이면 착륙, 아니면 `H`가 1 작은 이웃으로 간다.
3. 후보가 있으면 방법의 점수가 가장 높은 `c*`를 고르고, `c*`로 가는 최단 길의 첫 걸음을 낸다. 첫 걸음은 `T = bfs_distances3(passable(s.known), c*)`에서 `T[n] = T[pos] − 1`인 이웃 `n`으로 가는 방향이다. `astar3d`는 쓰지 않는다 (동점 규칙이 다르다).

**동점 규칙** — 확정:

- 점수가 같으면 `P[c]`가 작은 쪽, 그래도 같으면 `(z, y, x)`가 사전순으로 작은 쪽.
- 점수가 분수(`gain`, `gainlos`, `oracle`)면 `a/b`를 실수로 나누지 않고 정수 교차곱(`a₁·b₂`와 `a₂·b₁`)으로 비교한다.
- 최단 길의 첫 걸음이 여럿이면 방향 번호가 작은 쪽.

| 방법 | 지정 문자열 | 후보 | 점수 |
|---|---|---|---|
| 무작위 이동 | `random` | 방향 `d` 가운데 `mask[d]`가 참이고, 이웃 칸 `n`이 `H[n] ≥ 0`이며 `1 + H[n] ≤ b`인 것 | 무작위. 후보를 방향 번호 순으로 놓고 `cands[rng.integers(len(cands))]`. `rng = np.random.default_rng(seed)`는 `make_policy`에서 만든다 |
| 가까운 경계 | `nearest` | 경계 칸 | `−P[c]` |
| 이득 ÷ 거리 (가림 무시) | `gain` | 경계 칸 | `c`에서 반경 R 안(`dz² + dy² + dx² ≤ R²`, 5절과 같은 공)에 있는 건물 안의 `K_UNKNOWN` 칸 수 ÷ `P[c]` |
| 이득 ÷ 거리 (가림 계산) | `gainlos` | 경계 칸 | `c`에서 보일 `K_UNKNOWN` 칸 수 ÷ `P[c]`. 5절의 표로 계산하되 모름 칸은 비친다고 보고, `K_BLOCKED`만 가린다 |
| 지도를 아는 탐욕 탐사 | `oracle` | 실제 지도에서 갈 수 있는 모든 빈칸 | `c`에서 실제로 새로 드러날 빈칸 수(`sensor.visible(실제 지도, c, 표)` 가운데 지금 `K_UNKNOWN`인 빈칸) ÷ 실제 걸음 수. 0보다 큰 것만 |

- **경계 칸**: `K_FREE`인 칸 가운데 6방향 이웃(건물 안)에 `K_UNKNOWN`이 있는 칸. `frontier_cells(known) -> np.ndarray (M, 3)`가 `(z, y, x)` 사전순으로 돌려준다.
- `oracle`만 실제 지도를 쓴다. **`P`, `H`, `T`, 후보, 점수를 모두 실제 지도(`building.grid`)로 계산한다.** `H`는 `begin`에서 실제 지도로 한 번 구한다. 첫 걸음을 고르는 `T`를 본 지도로 계산하면 `c*`에 닿는 길이 없어 멈춘다.
- 반경 R은 `SENSOR_RADIUS`이고, `make_policy(..., sensor_radius=)`로 준 측정에서만 바뀐다. 환경의 반경과 같아야 한다.
- 드론이 선 칸은 경계 칸이 될 수 없다 (이웃이 모두 드러나 있다). 그래서 규칙 기반 탐사는 제자리에 머물지 않는다.
- **이 규칙이 귀환을 보장하는 이유**: 늘 `b ≥ H[pos]`가 유지된다. 후보로 한 걸음 가면 `H[새 칸] ≤ (P[c] − 1) + H[c] ≤ b − 1`이고, 귀환 중에는 `H`가 1씩 준다. 지도가 넓어지면 `H`는 줄기만 한다. 배터리가 0이 되면 `H[pos] = 0`, 곧 출발점이다.
- **다섯 방법(`random`, `nearest`, `gain`, `gainlos`, `oracle`) 모두 반드시 돌아온다.** `oracle`은 실제 지도의 `H`로 같은 논증이 성립한다. 귀환 성공률이 100%가 아니면 구현이 틀린 것이다.

## 11. 평가와 판정 (`evaluate.py`, dev2) — 서명은 확정, 판정 숫자는 초안

```python
evaluate(policy_spec, family, seedset, battery_spec, *, reps=1, name=None, sensor_radius=None) -> list[EpisodeRecord]
save_records(records, name) / load_records(name) -> list[EpisodeRecord]
summarize(records) -> dict
paired_verdict(policy_records, rule_records, *, min_diff=0.03, alpha=0.05, conditions=None) -> dict
sign_test_p(n_pos, n_neg) -> float      # 양쪽 꼬리 정확 이항 검정
```

- `evaluate`: `buildings(family, seedset)`의 건물마다, `reps`번씩 굴려 판마다 한 줄을 낸다. 굴린 기록을 `save_records(records, name)`로 저장하고 돌려준다. `name=None`이면 `record_name(...)`으로 짓는다. `sensor_radius`는 환경과 정책에 함께 넘긴다 (측정 전용).
- 환경은 `DroneExploreEnv(shield=(정책이 ppo+shield인가), sensor_radius=...)` 하나를 만들어 판마다 `reset(options=...)`으로 쓴다.
- `run_batch(policy_spec, family, seedset, battery_spec, *, reps=1, sensor_radius=None, workers=1) -> list[EpisodeRecord]`: 건물 단위로 프로세스 `workers`개에 나눠 굴리고 `(seed, rep)` 순서로 모은다. `workers`가 달라도 기록은 `decide_ms` 말고 같다. 학습한 정책(`ppo:`)은 spawn 프로세스로 굴린다(부모가 torch를 불러온 뒤 fork하면 멈춘다). 그래서 이것을 부르는 스크립트에는 `if __name__ == "__main__":` 가드가 있어야 한다. `save_batch(records, name, **meta)`는 기록과 `meta.json`을 쓴다. `evaluate`는 이 둘로 만든다.
- **정책을 만드는 때**: `random`은 판마다 `make_policy(spec, seed=building.seed * 1000 + rep)`로 새로 만든다. 나머지(결정적 규칙, `ppo`)는 `evaluate` 호출마다 한 번 만든다. 정책은 판 사이에 상태를 들고 가지 않으므로 결과는 같다.
- `reps`: 같은 건물을 굴리는 횟수. 결정적 방법은 1이다. `random`만 여러 번 굴린다 (`EXP-02`는 5).
- `summarize`의 키는 `contract.SUMMARY_KEYS`다: 판 수, 돌아온 판 수, 귀환 성공률과 95% 신뢰구간(Wilson), 유효 탐사율 평균, 탐사율 평균, 돌아온 판만의 탐사율 평균, 걸음 수의 중앙값(모든 판), 남은 배터리의 중앙값(돌아온 판만), 실패 내역(`returning_at_end`가 `True`인 판 = 돌아오다 모자람, `False` = 탐사하다 끊김). 돌아온 판이 없으면 돌아온 판만의 값은 `None`이다.
- `paired_verdict`:
  - 입력: 두 묶음을 합쳐 family 하나, level 하나, `sensor_radius` 하나여야 하고, 모든 줄이 `rep == 0`이어야 한다 (`rep ≠ 0`인 줄이 있으면 걸러 내지 않고 `ValueError`). 묶음 안에서 seed가 겹치거나 묶음이 비어도 `ValueError`. 두 묶음의 seed 집합이 정확히 같아야 한다.
  - 같은 `seed`끼리 짝을 지어 `d = eff_coverage(정책) − eff_coverage(규칙)`을 본다. `|d| ≤ 1e-12`이면 동점이다.
  - 돌려주는 키는 `contract.VERDICT_KEYS`다: `n`, `mean_policy`, `mean_rule`, `mean_diff`, `n_pos`, `n_neg`, `n_tie`, `p = sign_test_p(n_pos, n_neg)`, `verdict`, `diffs`(`[(seed, d), …]`, seed 순서). 그래프 2는 `diffs`를 그린다.
  - `verdict`: `conditions`에 `False`가 하나라도 있으면 `"undecidable"`. 아니면 `mean_diff ≤ 0`이면 `"rejected"`, `mean_diff ≥ min_diff`이고 `n_pos > n_neg`이고 `p < alpha`면 `"supported"`, 나머지는 `"deferred"`.
  - 추가 표본으로 다시 잴지는 함수가 아니라 `scripts/verdict.py`가 정한다 (`EXP-03` 10.1).
  - `scripts/verdict.py`(dev2)는 판정 수준 `L0.125`·`L0.25`·`L0.375`와 곡선 수준 `L0.5`·`L0.75`·`L1.0`을 기본으로 굴린다. `verdict.json`에는 `EXP-03` 9절 7번의 구조 외에 `criteria`, `conditions.sources`, `curve`(곡선 수준의 기록 이름 목록)가 더 들어간다. `EXP-03` 설계 문서는 고정돼 고치지 않으므로 여기에 적는다.
- `conditions`: `{"headroom_ok": bool, "policy_return_ok": bool, "rule_return_ok": bool}`. `None`이면 조건을 보지 않는다. 값은 함수가 재지 않고 `verdict.py`가 넣는다 (`EXP-03` 10.2).
- `sign_test_p(n_pos, n_neg)`: `n = n_pos + n_neg`, `k = min(n_pos, n_neg)`일 때 `min(1, 2 × Σ_{i ≤ k} C(n, i) / 2ⁿ)`. `n = 0`이면 1.0.
- 판정 규칙은 `docs/research/03.Experiments/EXP-03_rl-vs-frontier/00_실험_설계.md`의 10절과 같다. 숫자(`min_diff`, `alpha`)는 그 문서가 고정되면 여기 기본값을 맞춘다.
- 평가 때 PPO 정책은 넘겨받은 마스크를 적용한 뒤 가장 확률이 높은 행동을 고른다 (12절).

## 12. 학습 (`ppo.py`, dev1) — 서명은 확정, 설정은 초안

```python
class SmallCNN(BaseFeaturesExtractor): ...                 # map (MAP_CHANNELS, 21, 21) + vec (8,) -> 128
train(run, *, stages=(1, 2, 3, 4), total_steps, seed=0, n_envs=4, vec_env="dummy", on_checkpoint=None, resume=False, meta_extra=None,
      landing_bonus=0.0, outage_keep=0.0, init_from=None, **model_overrides) -> None
load_policy(path, *, deterministic=True) -> Policy         # 기본은 결정적 정책. SB3 import는 이 파일 안에서만
```

- `load_policy`가 돌려주는 정책은 `policy(obs, mask, state)`에서 **넘겨받은 `mask`를** `model.predict(obs, action_masks=mask, deterministic=deterministic)`에 넘긴다. `deterministic=False`는 진단용이다 (`eval_policy.py --stochastic`, 기록은 `outputs/eval_diag/stochastic/`). 판정과 관문 측정은 결정적 정책으로만 한다. 마스크를 무시하면 `ppo+shield`에서 막힌 행동이 나와 환경이 `ValueError`를 낸다.

- `init_from="<run>:<pct>"`면 그 체크포인트 모델과 `ckpt_p<pct>.json`의 단계·승급 창에서 시작하고, 새 run의 step은 0부터 센다 (0% 체크포인트 = 불러온 모델). `landing_bonus`, `outage_keep`은 학습 환경에 넘긴다. 셋 다 `meta.json`에 기록한다. `load_policy`는 torch 스레드를 1개로 둔다.
- `resume=True`면 마지막 체크포인트(모델과 그 옆의 `ckpt_p<pct>.json`: step, 단계, 승급 창, 판 수, 걸린 시간)에서 이어 돌린다. 그 뒤에 쓴 `train.csv` 줄은 지우고 `meta_resume_p<pct>.json`을 남긴다. 환경은 `seed + step`으로 다시 seed한다 (재현되지만 끊김 없이 돈 학습과 같지는 않다). 학습 처리량은 컨테이너 CPU 4개에서 약 310~420 step/초였고 `DummyVecEnv`가 `SubprocVecEnv`보다 빨랐다 (dev1 측정, 2026-12-01).
- `vec_env`는 `"dummy"` | `"subproc"`, `on_checkpoint(run, pct, path)`는 체크포인트를 남길 때마다 불린다 (`scripts/train_ppo.py --git-push`가 커밋·push에 쓴다), `model_overrides`는 PPO 설정(`n_steps`, `ent_coef` 등)을 바꾼다. `meta_extra`는 `meta.json`에 더할 항목이다 (탐색 run `ppo_probe_*`가 바꾼 것을 `probe`에 적는다, `scripts/probe_train.py`).
- 체크포인트를 `CHECKPOINT_PCTS`마다 `checkpoint_path(run, pct)`에 남긴다. 0%는 학습 전의 모델이다. 남길 때마다 커밋하고 push한다 (학습 스크립트가 하거나, 세션이 한다).
- 학습을 시작할 때 `write_run_meta(train_log_path(run).parent, run=…, stages=…, total_steps=…, seed=…, n_envs=…)`를 쓴다. 같은 커밋, 같은 seed면 같은 학습이 되도록 SB3의 `seed`와 환경의 `reset(seed=…)`을 모두 이 seed에서 만든다 (CPU 학습에서도 스레드 수에 따라 조금 달라질 수 있다는 점을 보고에 적는다).
- 학습 기록을 `train_log_path(run)`에 `TRAIN_LOG_COLUMNS` 열로 남긴다.
- 커리큘럼: 승급 조건은 `PROMOTE_*` 상수, 섞는 비율은 `MIX_PREV`. 흐름은 `03-flows.md`의 "커리큘럼".
  - `info["stage"]`가 현재 단계인 판만 센다. 앞 단계에서 섞여 온 판과 승급 직전에 시작한 판은 세지 않는다.
  - 창에 현재 단계의 판이 `PROMOTE_WINDOW`개 찼을 때만 승급을 판정한다. 승급하면 창을 비운다.
  - `stages`의 마지막 단계에서는 승급하지 않는다 (예: 학습 시험 `stages=(1, 2)`는 2단계에서 멈춘다).
  - 단계를 바꿀 때는 `env_method("set_stage", k, MIX_PREV)`를 부른다 (8절).
- 초안 설정: γ = 1.0, n_steps = 1024, batch = 256, n_epochs = 10, ent_coef = 0.01, 환경 4개(`DummyVecEnv`와 `SubprocVecEnv` 가운데 학습 시험에서 빠른 쪽), CPU, `torch.set_num_threads(2)`. 클라우드 세션 컨테이너는 CPU 4개다.

## 12b. 상위 행동 (`frontier.candidates`는 dev2, `macro.py`·`ppo.py`는 dev1) — 초안 (결정 24, 2026-12-01)

정책은 한 칸씩 움직이지 않는다. 결정할 때마다 경계 후보 `CAND_K`개 가운데 하나를 고르거나 귀환을 고르고, 이동은 매크로 제어기가 한다. 환경 `DroneExploreEnv`, 보상, 종료, 배터리, 기록(`EpisodeRecord`의 `actions`는 지금처럼 기본 행동 0~6)은 바꾸지 않는다.

```python
# frontier.py (dev2)
@dataclass(frozen=True)
class Candidates:
    cells: np.ndarray      # (n, 3) int, n <= CAND_K, 순위 순
    p: np.ndarray          # (n,) int  지금 위치에서 그 칸까지 걸음 (passable(known) 위 최단거리)
    h: np.ndarray          # (n,) int  그 칸에서 출발점까지 걸음 (state.dist_home)
    los_gain: np.ndarray   # (n,) int  gainlos의 분자 (los_gain_scores)
    ball_gain: np.ndarray  # (n,) int  gain의 분자 (gain_scores)
candidates(state, *, k=CAND_K, table=None, radius=None, shield=False) -> Candidates
hl_features(cand, state) -> np.ndarray     # (CAND_K * CAND_FEATS,) float32
hl_mask(cand) -> np.ndarray                # (HL_N_ACTIONS,) bool; 빈 칸은 False, A_RETURN은 늘 True

# macro.py (dev1)
class MacroController:                     # 상위 행동 하나를 기본 행동으로 푼다
    def reset(self) -> None
    def needs_decision(self, state) -> bool
    def start(self, hl_action: int, cand: Candidates) -> None
    def next_action(self, state) -> int    # 기본 행동 0~6
class HighLevelEnv(gym.Env):               # DroneExploreEnv를 감싼다. 인자는 DroneExploreEnv와 같다
    observation_space = Box(-inf, inf, (HL_OBS_DIM,), float32); action_space = Discrete(HL_N_ACTIONS)
    reset / step / action_masks / set_stage / state
class HLPolicy:                            # contract.Policy. 평가·기록·장면은 이것으로 기본 행동 판을 만든다
    def __init__(self, model, *, deterministic=True, shield=False)
    def __call__(self, obs, mask, state) -> int
```

- **후보:** `frontier_cells(state.known)` 가운데 `P >= 1`, `H >= 0`, `P <= battery`인 칸. `P + H <= battery`는 거르지 않는다 (귀환 시점은 정책이 배운다). `shield=True`면 `P + H <= battery`도 거른다 (`ppo+shield`). 순위는 `pick_best`와 같은 비교로 `los_gain / P`가 큰 순, 같으면 `P`가 작은 순, 그다음 칸 튜플이 작은 순. 앞의 `k`개만 남긴다. 그러므로 후보가 있고 모두 `P + H <= battery`이면 0번 칸은 `gainlos`가 고르는 칸이다 (시험으로 확인).
- **특징 (칸 i, 없는 칸은 모두 0):** `[1, P/BATTERY_NORM, H/BATTERY_NORM, (battery − P − H)/BATTERY_NORM, los_gain/GAIN_NORM, ball_gain/GAIN_NORM, (los_gain/P)/GAIN_NORM, (z_c − z)/HEIGHT_MAX, (y_c − y)/SIZE_MAX, (x_c − x)/SIZE_MAX]`. 관측은 `concat(hl_features(cand, state), obs["vec"])`, 길이 `HL_OBS_DIM`.
- **매크로 규칙 (환경과 정책이 같은 코드를 쓴다):** 기본 행동을 하나 내기 전마다 `needs_decision(state)`을 본다. 진행 중인 매크로가 없거나, 후보 칸 매크로인데 `pos == c`이거나 `c`가 더는 경계 칸이 아니면 결정이 필요하다. 귀환 매크로는 판이 끝날 때까지 결정을 다시 하지 않는다.
  - 후보 칸 `c`: `first_step(passable(known), pos, c)`.
  - 귀환(`A_RETURN`): `home_step(state, dist_home)`. 출발점이면 착륙한다.
- **`HighLevelEnv.step(a)`:** 매크로를 시작하고, 결정이 필요해지거나 판이 끝날 때까지 기본 환경을 굴린다. 보상은 그동안 받은 기본 보상의 합이다. `info`는 마지막 기본 `info`에 `macro_len`(기본 걸음 수)을 더한 것이다. 후보가 없으면 `A_RETURN`만 열린다. 막힌 행동이면 `ValueError`.
- **`HLPolicy`:** `state.steps == 0`이면 매크로를 비운다 (판 사이에 상태를 들고 가지 않는다). 결정이 필요하면 `model.predict(관측, action_masks=hl_mask(cand), deterministic=deterministic)`로 고른다. 넘겨받은 기본 `mask`는 기본 행동이 열려 있는지 확인하는 데만 쓴다.
- **같음 시험 (dev3):** 같은 건물·배터리·모델에서 `HighLevelEnv`로 굴린 기본 행동열과 `rollout.run_episode(env, HLPolicy(model))`의 행동열, 성공, 탐사율이 같아야 한다 (seed 20개).
- **학습:** `train(..., kind="hl")`이면 `HighLevelEnv`와 MLP 정책을 쓴다 (설정은 dev1이 정해 `meta.json`과 보고에 적는다). 학습 기록의 `global_step`, `ep_len_mean`은 결정 횟수다. `load_policy(path, *, deterministic=True, shield=False)`는 관측 공간이 `(HL_OBS_DIM,)`인 모델이면 `HLPolicy`를 돌려준다. 그래서 `evaluate`, `eval_policy.py`, 장면 스크립트는 고치지 않는다 (`ppo+shield`면 `shield=True`로 부른다, dev2).
- 기본 행동 정책(`kind="cnn"`, 지금까지의 `ppo_curr_*`)은 보조 결과로 남긴다. 판정 대상 `ppo`는 상위 행동 정책이다.

## 12c. 선택만 배우는 정책 (`frontier.py`는 dev2, `select.py`·`ppo.py`는 dev1) — 초안 (결정 25, `EXP-05`, 2026-12-01)

귀환은 규칙이 정하고, 정책은 "갔다가 돌아올 수 있는" 경계 후보 `SEL_K = 16`개 가운데 고르기만 한다. 환경 `DroneExploreEnv`, 보상, 종료, 배터리, 기록(기본 행동 0~6)은 그대로다. 12b절의 상수·함수·체크포인트(`hl_curr_16`, `hl_tight_16`)는 그대로 두고 계속 불러 평가할 수 있어야 한다.

```python
# frontier.py (dev2)
sel_features(cand, state) -> np.ndarray     # (SEL_K * SEL_FEATS,) float32
sel_mask(cand) -> np.ndarray                # (SEL_N_ACTIONS,) bool
class HLFirst:                              # "hl_first_a" / "hl_first_b": 늘 0번 후보, 후보 없으면 귀환
    def __init__(self, redecide: str)       # "A" | "B"

# macro.py (dev1): MacroController에 인자 두 개를 더한다. 기본값이면 12b와 똑같이 동작한다.
MacroController(*, n_cand=CAND_K, redecide="A")   # 귀환 행동 번호 = n_cand

# select.py (dev1)
class SelectEnv(gym.Env):                   # DroneExploreEnv를 감싼다. 인자는 DroneExploreEnv와 같고 redecide를 더 받는다
    observation_space = Box(-inf, inf, (SEL_OBS_DIM,), float32); action_space = Discrete(SEL_N_ACTIONS)
class SelectPolicy:                         # contract.Policy
    def __init__(self, model, *, deterministic=True, redecide)
```

- **후보:** `frontier.candidates(state, k=SEL_K, shield=True)`. 즉 `P >= 1`, `H >= 0`, `P + H <= battery`, `gainlos` 순. 0번 후보는 `gainlos`가 고를 칸이다.
- **마스크 `sel_mask`:** 후보가 하나라도 있으면 그 칸들만 열고 `SEL_A_RETURN`은 닫는다. 후보가 없으면 `SEL_A_RETURN`만 연다. 그래서 정책의 귀환 성공률은 구조상 1.00이다 (시험으로 확인).
- **특징 `sel_features` (칸 i, 없는 칸은 모두 0):** 12b의 10개 그대로, 이어서 `P / battery`, `(P + H) / battery`, `(los_gain / P) / max_j(los_gain_j / P_j)` (그 결정의 후보 가운데 최댓값, 0번은 1.0). 관측은 `concat(sel_features, obs["vec"])`, 길이 `SEL_OBS_DIM = 216`.
- **다시 결정하는 규칙 (`redecide`):**
  - `"A"`: 12b와 같다 (목표에 닿았거나 목표가 더는 경계 칸이 아닐 때).
  - `"B"`: A, 또는 바로 앞 걸음에서 새 칸이 하나라도 드러났을 때. 판정은 `state.steps > 0 and (state.reveal_step == state.steps).any()`.
  - 어느 쪽을 쓸지는 `EXP-05` 0단계(`hl_first_a`, `hl_first_b`)로 정해 이 절에 적는다. 정한 규칙을 학습·평가·32칸에 똑같이 쓴다.
  - **정함: `"B"` (2026-12-01, `EXP-05` 2.3절 기준).** 32칸 세 수준 평균 유효 탐사율 A 0.6076, B 0.6150, B − A = +0.74%p ≥ 0.5%p. B의 결정 수는 A의 약 1.7~1.9배다 (32칸 L0.25 판당 116 대 63). 기록 `outputs/exp/exp05_selection-policy-16-trial/stage0.csv`, `stage0_choice.json`.
- **신경망 (결정 25 2.3절):** 후보 인코더 [후보 특징 13, 벡터 8] → 64 → 64 (모든 후보 같은 가중치). 문맥은 있는 후보 인코딩의 평균과 최댓값 (128). 후보 점수 [인코딩, 문맥] → 64 → 1. 가치 [문맥, 벡터] → 64 → 1. 귀환의 logit은 상수. 시험: 후보 순서를 바꾸면 logit도 같은 순서로 바뀐다.
- **학습 (결정 25 2.4절):** 흉내 단계(`hl_first_<규칙>`으로 학습 seed 건물 2,000판, 정책은 라벨 스무딩 0.1 교차 엔트로피로 0번, 가치는 남은 보상 합 회귀, 끝난 모델 = 0% 체크포인트) → `MaskablePPO` 이어 학습 (lr 1e-4, ent_coef 0.003, n_steps 256 × 4, batch 256, epochs 5, target_kl 0.02, γ 1.0). 커리큘럼 없이 목표 단계 하나, `--stage-levels <k>:0.125:0.75`. `train(..., kind="sel")`, `train_ppo.py --kind sel`. 세부(최적화 설정, epoch 수, 이름)는 dev1이 정해 `meta.json`과 보고에 적는다.
- **`load_policy`:** 관측 공간이 `(SEL_OBS_DIM,)`이면 `SelectPolicy`, `(HL_OBS_DIM,)`이면 `HLPolicy`, 그 밖은 기본 행동 정책. `redecide`는 체크포인트 옆 `ckpt_p<pct>.json`이나 run의 `meta.json`에서 읽는다.
- **같음 시험:** 같은 건물·배터리·모델에서 `SelectEnv`의 기본 행동열과 `run_episode(env, SelectPolicy(model))`의 행동열·성공·탐사율이 같다 (규칙 A·B 모두).

## 12d. 지도 조각 정책 (`gainpred.py`는 dev2, `mapsel.py`·`ppo.py`는 dev1) — 초안 (결정 26, `EXP-07`, 2026-12-01)

12c(후보 16개, 귀환 규칙, 다시 결정 규칙 B)에 후보 주변 지도 조각과 고정 이득 예측기를 더한다. 12b·12c의 상수·함수·체크포인트(`hl_*`, `sel_*`)와 기본 행동 체크포인트는 그대로 두고 계속 불러 평가할 수 있어야 한다.

```python
# gainpred.py (dev2) — scripts/exp06_gain_pred.py의 조각·예측기 코드를 옮긴다. exp06 스크립트는 이것을 import한다.
PATCH_R = 6                                  # 조각 반지름: 13 x 13
patch_at(known, cell) -> np.ndarray          # (HEIGHT_MAX, 13, 13) uint8 코드 (K_UNKNOWN / K_FREE / K_BLOCKED)
                                             # 건물 밖과 없는 층은 K_BLOCKED
cand_patches(state, cand) -> np.ndarray      # (SEL_K, HEIGHT_MAX, 13, 13) uint8, 빈 칸은 모두 0
class PatchPredictor(nn.Module):             # EXP-06 patch와 같은 구조. forward(feats21, patch_onehot) -> 예측 이득
load_predictor(path) -> PatchPredictor       # eval 모드, 가중치 고정
predict_gain(model, cand, state, vec) -> np.ndarray   # (n,) 예측 이득, 후보 n개
train_predictor(data, *, seed, val_seed) -> PatchPredictor  # EXP-06의 학습 방법 그대로. val_seed는 건물 80/20 나눔의 seed (EXP-06은 자료 seed 6)
collect_data(*, data_seed, episodes, ...) -> data     # EXP-06의 collect 그대로 (hl_first_b, 학습 seed 건물)

# mapsel.py (dev1)
class MapSelectEnv(SelectEnv):               # 관측만 다르다. 인자는 SelectEnv와 같다
    observation_space = Dict({"feat": Box(-inf, inf, (SEL_OBS_DIM,), float32),
                              "patch": Box(0, 2, (SEL_K, HEIGHT_MAX, 13, 13), uint8)})
class MapPolicyNet(MaskableActorCriticPolicy) # 결정 26 2.3: 고정 예측기 + 잔차(마지막 층 0 시작) + 가치
class MapSelectPolicy:                       # contract.Policy. __init__(model, *, deterministic=True, redecide)
```

- **후보, 마스크, 다시 결정:** 12c와 같다 (`candidates(k=SEL_K, shield=True)`, `sel_mask`, 규칙 B). 귀환 성공률은 구조상 1.00이다.
- **관측:** `"feat"`는 12c의 216개 그대로, `"patch"`는 후보마다 `patch_at(known, 후보 칸)`. 조각의 형식(uint8, 전송 방식)은 dev1이 속도에 맞게 바꿔도 된다. 바꾸면 이 절을 고쳐 달라고 알린다.
- **점수 (결정 26 2.3):** logit_i = k × (예측 이득_i ÷ P_i) ÷ max_j(예측 이득_j ÷ P_j) + 잔차_i. 잔차는 [예측기의 후보 인코딩, 문맥(평균·최댓값), 벡터]에서, 마지막 층 0 시작. 가치는 [문맥, 벡터] → 1. 예측기 가중치는 PPO 동안 고정. k는 0%를 확률적으로 굴릴 때 가장 높은 후보의 확률이 평균 약 0.9가 되게 정해 `meta.json`에 적는다.
- **요구 성질 (시험):** 후보 순서를 바꾸면 logit도 같은 순서로 바뀐다. 0% 체크포인트의 결정적 선택이 `pred_patch`와 95% 이상 같다 (동점 제외). `MapSelectEnv`와 `run_episode(env, MapSelectPolicy(model))`의 행동열이 같다. 25% 체크포인트에서 `--resume`이 된다.
- **학습:** `train(..., kind="map", predictor=<경로>)`, `train_ppo.py --kind map --predictor <경로>`. 가치 사전 학습(0% 정책으로 학습 seed 건물 500판 이상, 남은 보상 합 회귀) → 0% 체크포인트 → `MaskablePPO` (결정 25 2.4 설정). 4단계만, `--stage-levels 4:0.125:0.75`, `--redecide B`.
- **예측기 파일:** seed 0은 `outputs/exp/exp06_map-patch-gain-prediction/models/patch.pt` (EXP-06 그대로). seed 1·2는 `outputs/models/gainpred_s1/patch.pt`, `outputs/models/gainpred_s2/patch.pt` (자료 seed와 학습 seed를 바꿔 새로 학습, 자료·meta 함께 추적).
- **`load_policy`:** 관측이 `Dict`이고 `"patch"`가 있으면 `MapSelectPolicy`, `(SEL_OBS_DIM,)`이면 `SelectPolicy`, `(HL_OBS_DIM,)`이면 `HLPolicy`, 그 밖은 기본 행동 정책. 예측기 경로와 `redecide`는 체크포인트 옆 json이나 run의 `meta.json`에서 읽는다 (예측기 가중치를 모델 안에 저장해도 된다).

## 13. 화면 (`render.py`, `record.py`, `plots.py`, `viewer.py`, dev3) — 확정

```python
render.draw_top(building, known, cells, *, battery, battery0, cell_px=16, marks=None) -> np.ndarray     # (h, w, 3) uint8
render.draw_layers(building, known, cells, *, cell_px=8) -> np.ndarray
render.caption(frame, lines) -> np.ndarray       # 프레임 아래에 글자 줄을 붙인다
record.known_at(trace, t) -> np.ndarray          # t걸음까지 드러난 지도. reveal_step에서 만든다
record.trace_frames(trace, *, view="top", title=None, marks=None, notes=None) -> list[np.ndarray]     # view: "top" | "layers"
record.side_by_side(traces, labels, *, title=None, marks=None, notes=None) -> list[np.ndarray]
record.write_gif(frames, path, *, fps=10) / record.write_still(frame, path)
plots.battery_curve(records_by_label, *, summarize=None, dashed=()) -> Figure   # dict[str, list[EpisodeRecord]]. dashed의 이름표는 점선
plots.paired_bars(verdict, *, min_diff=None, title=None) -> Figure   # paired_verdict의 결과 dict. min_diff를 주면 판정 기준선
plots.verdict_summary(levels, *, min_diff, title=None) -> Figure       # 수준별 라운드의 짝 차이 평균 막대와 최종 판정 (verdict.json의 levels)
plots.training_curve(run) -> Figure
plots.learning_panels(left, right, *, left_xlabel, left_ylabel, right_xlabel, right_ylabel, right_points=None,
                      right_line=None, left_title=None, right_title=None, note="") -> Figure   # 가로축 단위가 다른 학습 곡선 두 칸. 기준선 contract.PROMOTE_RETURN_RATE
plots.margin_hist(records_by_label) -> Figure        # dict[str, list[EpisodeRecord]]
plots.height_hist(traces_by_label) -> Figure         # dict[str, list[EpisodeTrace]]
viewer.build_payload(trace, *, title=None, decisions=None) -> dict   # 3D 화면이 읽는 JSON
viewer.page_html(payload, *, plotly_src=None) -> str / viewer.write_html(trace, path, *, title=None, inline=True, decisions=None) -> Path
# inline=False면 outputs/scenes/assets/plotly.min.js를 상대 경로로 읽는다 (장면·확인용). 단독 배포(--out)는 inline
```

- 선택 인자 (2026-12-01, dev3 장면 11, 기존 호출은 그대로): `marks`는 `[(cell, rgb)]`로 칸에 사각 테두리를 그린다 (`side_by_side`는 trace마다). `notes`는 걸음마다 숫자 줄 뒤에 붙는 짧은 글자다. `decisions`는 걸음마다 `None` 또는 `{"goal": Cell3 | None(귀환), "cands": [Cell3, ...](순위 순), "rank": int | None}`이다. 3D 화면: 목표 칸 금색 테두리, 0번 후보 보라 테두리(목표가 0번이면 생략), 그 밖의 후보 회색 점, 보이는 층 자르기를 따른다.

- 입력은 `EpisodeTrace`다. 평가 기록에서 장면을 만들 때는 장면 스크립트가 `rollout.replay(env, building, rec.battery0, rec.actions, expect=rec)`로 판을 다시 굴려 `EpisodeTrace`를 얻는다.
- 그림 함수의 `cells`는 `trace.cells[: t + 1]`이다. 드론은 `cells[-1]`에 있다.
- **위에서 본 지도의 색** (기둥 하나 = 칸 하나): 그 기둥에서 드러난 층 수 `r`, 그중 빈칸 `f`, 높이 `h = building.height`. `r = 0`이면 회색(128). 아니면 바탕값 `base = 64 + 191 × f ÷ r`(다 빈칸이면 밝게, 다 막힘이면 어둡게)를 드러난 비율만큼 회색에서 옮긴다: `v = 128 + (base − 128) × r ÷ h`. 드론이 지나온 길은 선, 드론은 점, 출발점은 표식. 배터리 막대를 함께 그린다.
- `draw_top`의 출력 크기는 `building.size`와 `cell_px`로만 정해진다 (배터리 막대 자리 포함). `side_by_side`는 같은 높이로 맞춘 프레임을 가로로 붙이고, 길이가 다르면 짧은 쪽의 마지막 프레임을 유지한다.
- 프레임 글자는 숫자와 짧은 영어 약어로 쓴다 (`step 120  cov 0.54  batt 80  margin 12`). 한글 글꼴 문제를 피한다. 마지막 프레임에는 `LANDED` 또는 `BATTERY OUT`을 적는다. 글자는 `render.caption`이 그린다 (pygame은 `render.py` 안에서만).
- `plots`의 함수는 matplotlib `Figure`를 돌려주고, 저장은 부른 쪽이 한다(`fig.savefig`). 백엔드는 `Agg`. 한글 글꼴은 `AppleSDGothicNeo`, `NanumGothic`, `Noto Sans CJK KR` 순서로 찾고, 없으면 경고를 내고 기본 글꼴을 쓴다.
  - `battery_curve`: 이름표마다 수준(`level`)별 유효 탐사율 평균의 선, 아래 칸에 귀환 성공률(Wilson 구간). `level`이 `None`인 기록은 뺀다. (이름표, 수준) 묶음마다 `evaluate.summarize`를 불러 그 값을 그린다. `summarize=None`이면 함수 안에서 늦게 import한다 (시험에서는 손으로 만든 함수를 넘긴다).
  - `margin_hist`: 돌아온 판의 `battery_left`만 그린다.
  - `height_hist`: `trace.cells`의 z를 걸음마다 세어 높이별 비율로 그린다 (기록을 다시 굴려 얻은 trace).
- **3D 화면의 칸**: 드러난 막힘 칸은 불투명한 정육면체(드론보다 높은 층의 것은 불투명도 0.3, 2026-12-01 사용자 결정: 벽 뒤의 드론이 가려지지 않게), 아직 모르는 실제 막힘 칸은 흐린 회색 반투명, 빈칸은 그리지 않는다. 드론과 지나온 길을 그린다. "보이는 층 z ≤"로 자르면 지나온 길도 자른다.
- 화면 없이 동작해야 한다.
- 3D 화면은 `127.0.0.1`에서만 연다.
