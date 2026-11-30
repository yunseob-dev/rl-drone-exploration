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

## 2. 상수

| 상수 | 값 | 상태 | 뜻 |
|---|---|---|---|
| `N_MOVES` | 6 | 확정 | 이동 행동 수. 행동 0~5는 `DIRS3`와 같은 번호 |
| `A_LAND` | 6 | 확정 | 착륙 행동의 번호 |
| `N_ACTIONS` | 7 | 확정 | 행동 수 |
| `VIEW` | 21 | 확정 | 지도 조각의 수평 크기. 드론이 가운데(10, 10) |
| `VEC_DIM` | 8 | 확정 | 벡터 관측의 길이 |
| `SIZE_MAX` | 32 | 초안 | 가장 큰 건물의 한 변. 정규화에 쓴다 |
| `HEIGHT_MAX` | 6 | 초안 (`EXP-01`에서 6 또는 8로 확정) | 가장 높은 건물의 높이. 관측의 층 수를 정한다 |
| `MAP_CHANNELS` | `3 × HEIGHT_MAX` | — | 지도 조각의 채널 수 |
| `SENSOR_RADIUS` | 6 | 초안 (`EXP-02`에서 확정) | 센서 반경 (유클리드, 칸) |
| `LINTEL_DEPTH` | 2 | 초안 (`EXP-01`에서 확정) | 문 위 벽이 천장에서 내려오는 칸 수 |
| `BATTERY_NORM` | 256.0 | 초안 (`EXP-02` 뒤 확정) | 배터리와 귀환 거리를 나누는 값 |
| `C_BATTERY` | 0.5 | **임시값** (`EXP-02`에서 잰다) | 기준 배터리 = `C_BATTERY` × 갈 수 있는 바닥 칸 수 |
| `R_REVEAL` | 10.0 | 초안 | 탐사 보상의 크기. 한 판의 합이 `R_REVEAL` × 탐사율 |
| `PROMOTE_RETURN_RATE` | 0.8 | 초안 | 승급에 필요한 최근 100판 귀환 성공률 |
| `PROMOTE_COVERAGE` | `{1: 0.3, 2: 0.3, 3: 0.3}` | **임시값** (`EXP-02` 뒤 채운다) | 승급에 필요한 최근 100판 유효 탐사율 평균. 단계별 |
| `PROMOTE_WINDOW` | 100 | 확정 | 승급 판정에 보는 판 수 |
| `MIX_PREV` | 0.2 | 확정 | 승급 뒤 **바로 앞 단계 하나**를 섞는 비율. 판마다 이 확률로 앞 단계에서, 나머지는 현재 단계에서 뽑는다 |
| `CHECKPOINT_PCTS` | `(0, 25, 50, 100)` | 확정 | 체크포인트를 남기는 시점 (계획한 학습량의 %) |

- `HEIGHT_MAX`, `VIEW`, `VEC_DIM`은 관측 모양을 정한다. **본 학습을 시작한 뒤에는 바꾸지 않는다.**
- `SENSOR_RADIUS`와 건물 생성기 인자는 건물과 탐사율을 바꾼다. **`EXP-02`가 끝난 뒤에는 바꾸지 않는다.**

### seed 묶음 — 확정

| 이름 | 범위 | 지정 문자열 | 쓰임 |
|---|---|---|---|
| `TRAIN_SEED_RANGE` | 0 ~ 999,999 | — | 학습 |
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
    method: str               # "random" | "nearest" | "gain" | "gainlos" | "oracle" | "ppo" | "ppo+shield"
    run: str                  # 학습 run 이름. 규칙 기반 방법은 method와 같다
    family: str               # "stage4" 같은 건물 묶음
    seed: int
    size: int
    height: int
    level: float | None       # 배터리 수준 (기준 배터리의 배수). 절대값으로 줬으면 None
    battery0: int
    success: bool
    fail_reason: str | None
    steps: int                # 이동 걸음 수
    coverage: float           # 판이 끝났을 때의 탐사율
    eff_coverage: float       # success면 coverage, 아니면 0.0
    battery_left: int
    n_reachable: int
    floor_cells: int
    home_dist_end: int        # 판이 끝났을 때의 귀환 거리
    rep: int                  # 같은 건물을 여러 번 굴릴 때의 번호. 한 번만 굴리면 0
    returning_at_end: bool | None   # 실패한 판만: dist_home[-1] < dist_home[max(0, len - 6)]. 성공한 판은 None
    neg_margin_step: int | None     # 귀환 여유(배터리 − 귀환 거리)가 처음 음수가 된 걸음. 없으면 None
    mean_z: float             # 머문 높이의 평균
    decide_ms: float
    actions: list[int]        # CSV에는 JSON 문자열로. 장면은 이것을 다시 굴려 만든다
```

- `EpisodeRecord.to_row()` / `from_row(row)`가 CSV 한 줄과 오간다. `EVAL_RECORD_COLUMNS`가 열 순서다.
- **열을 더하거나 빼려면 조율 세션에 요청한다.** dev2가 쓰고 dev3이 읽는다.
- 건물은 `finish_building(grid, start, seed, params) -> Building`으로만 만든다. 이 함수가 출발점이 빈칸인지 확인하고 `n_reachable`과 `floor_cells`를 채운다. 생성기와 시험용 건물이 같은 함수를 쓴다.
- 시험용 건물: `fixture_building()` (8×8×3, 선반 하나, 책상 하나, 문 위 벽이 있는 문 하나)와 `parse_building(layers)`. 생성기가 병합되기 전에는 이것으로 개발하고 시험한다.

### 학습 기록 CSV — 확정

`TRAIN_LOG_COLUMNS = ("global_step", "episodes", "curriculum_stage", "size", "height", "return_rate", "eff_coverage_mean", "coverage_mean", "ep_len_mean", "ep_reward_mean", "fps")`

- `return_rate`, `eff_coverage_mean`, `coverage_mean`, `ep_len_mean`, `ep_reward_mean`은 최근 100판의 평균이다. 현재 단계의 판만 센다.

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

- 걸음 수(최단 거리)는 **`mapgen3d.bfs_distances3(passable(known), src)`** 가 기준이다. 이미 있는 함수다. 못 가는 칸은 −1이다.
- 귀환 거리 (`homing.py`, dev1): `dist_field(known, src) -> np.ndarray`는 위 기준과 같은 값을 낸다. `HomeField`는 `reset(known, start)`, `update(known, new_free_cells)`, 속성 `dist`를 갖고, 지도가 바뀐 걸음에서만 고친다. 걸음마다 `dist`가 기준과 같아야 한다.

## 5. 센서 (`sensor.py`, dev1) — 규칙은 확정, 반경은 초안

**보이는 조건**: 드론 칸 p에서 대상 칸 t가 보인다 ⟺ 두 칸의 **중심을 잇는 선분에 닿는 모든 칸**(p와 t는 빼고)이 실제 지도에서 빈칸이다.

- "닿는다"는 칸의 닫힌 정육면체(면, 모서리, 꼭짓점 포함)와 선분이 만난다는 뜻이다. 선분이 두 칸의 모서리를 정확히 지나면 그 모서리에 맞닿은 칸이 모두 빈칸이어야 한다. **막힌 칸 둘 사이의 대각선 틈으로는 보이지 않는다.**
- 대상은 p에서 유클리드 거리 `SENSOR_RADIUS` 이하인 칸이다 (`dz² + dy² + dx² ≤ R²`). 건물 밖은 대상이 아니다.
- 보이는 칸이 빈칸이면 `K_FREE`, 막힌 칸이면 `K_BLOCKED`가 된다. 드론이 있는 칸은 늘 보인다.
- 한 번 드러난 칸은 바뀌지 않는다.

| 함수 | 뜻 |
|---|---|
| `blockers(offset) -> list[Cell3]` | 원점에서 `offset`까지의 선분에 닿는 칸의 offset 목록 (양 끝 제외). 정수 계산으로 정확히 구한다. 시험의 기준 정의다 |
| `ray_table(radius=SENSOR_RADIUS) -> RayTable` | 반경 안의 모든 offset과 그 `blockers`를 미리 계산한 표. 한 번만 만든다 |
| `visible(grid, pos, table) -> np.ndarray` | 실제 지도에서 `pos`에 섰을 때 보이는 칸들의 `(M, 3)` 좌표 |
| `reveal(grid, known, reveal_step, pos, step, table) -> int` | `known`과 `reveal_step`을 제자리에서 고친다. 새로 `K_FREE`가 된 칸의 수를 돌려준다 |

기준 정의의 예 (offset은 `(dz, dy, dx)`):

| offset | `blockers` |
|---|---|
| `(0, 0, 1)` | 없음 |
| `(0, 0, 2)` | `(0, 0, 1)` |
| `(0, 1, 1)` | `(0, 0, 1)`, `(0, 1, 0)` |
| `(0, 1, 2)` | `(0, 0, 1)`, `(0, 1, 1)` |
| `(1, 1, 1)` | `(0, 0, 1)`, `(0, 1, 0)`, `(1, 0, 0)`, `(0, 1, 1)`, `(1, 0, 1)`, `(1, 1, 0)` |

- 이 규칙에서 **보이는 빈칸은 반드시 드론 칸과 6방향으로 이어져 있다.** 그래서 드러난 빈칸은 모두 갈 수 있는 빈칸이고, 탐사율이 1을 넘지 않는다. 시험으로 확인한다 (`04-test-plan.md`).
- 인접한 6칸은 늘 보인다. 그래서 이동 마스크는 드론이 본 지도만으로 계산한 것과 같다.

## 6. 건물 생성기 (`building.py`, `mapgen.py`, dev1) — 순서는 확정, 숫자는 초안

```python
mapgen.generate_with_doors(size, seed, **plan_args) -> tuple[Instance, np.ndarray]   # (평면, 문 칸 (H, W) bool)
building.generate(size, seed, *, height, furniture_density=0.12, mix=(0.4, 0.3, 0.3),
                  lintel_depth=LINTEL_DEPTH, **plan_args) -> Building
building.stage_building(k, seed) -> Building
```

만드는 순서:

1. **바닥 평면**은 `mapgen.generate(size, seed, **plan_args)`와 같은 평면이다. 문 칸은 생성기가 벽을 세울 때 뚫은 칸이다. `generate_with_doors`는 그 칸을 함께 돌려준다. **기존 `generate`의 출력은 한 칸도 바뀌지 않는다.**
2. 평면의 벽을 모든 높이에 세운다.
3. **문 위 벽**: 문 칸의 `z ≥ height − lintel_depth`를 막는다. 높이 6칸이면 문은 아래 4칸, 높이 4칸이면 아래 2칸이 뚫린다.
4. **가구와 보**: 폭 1칸의 직선 막대를 놓는다. 종류는 `mix`의 비율(선반, 책상, 보)로 뽑는다.

   | 종류 | 막는 높이 | 높이 6칸일 때 | 높이 4칸일 때 |
   |---|---|---|---|
   | 선반 | `0 ≤ z < height − 2` | z = 0~3 | z = 0~1 |
   | 책상 | `z = 1` | z = 1 | z = 1 |
   | 보 | `z ≥ height − 2` | z = 4~5 | z = 2~3 |

   - 막대 하나: 갈 수 있는 바닥 칸 하나를 뽑고, 방향(가로, 세로)을 반반으로 뽑아, 양쪽으로 벽이나 문 칸에 닿거나 길이가 `size // 2`가 될 때까지 늘인다. 양쪽을 번갈아 한 칸씩 늘인다.
   - 막대의 발자국이 갈 수 있는 바닥 칸의 `furniture_density`가 될 때까지 놓는다.
   - 놓지 않는 막대: 3칸보다 짧은 것, 문 칸이나 출발점 기둥을 지나는 것, 기둥 하나를 통째로 막는 것, 갈 수 있는 빈 공간을 둘로 가르는 것.
5. **출발점**: `(y, x)`는 평면의 시작 칸, `z = 0`이다.
6. `finish_building`으로 마무리한다. 갈 수 있는 빈칸이 50개보다 적으면 가구만 다시 뽑는다. 20번 해도 안 되면 `RuntimeError`.

- 가구를 뽑는 난수는 평면의 난수와 따로 둔다 (`np.random.default_rng([seed, 7])`). **평면은 높이와 가구에 따라 달라지지 않는다.**
- 같은 `(size, seed, height, 인자)`면 항상 같은 건물이다. `params`에 모든 인자와 생성기 이름 `"floor-v1"`을 적는다.
- 3·4단계의 seed s 건물은 같은 건물이다 (7절).
- **`EXP-01`에서 인자를 확정한 뒤에는 생성기를 고치지 않는다.** 평가 건물의 해시를 시험으로 고정한다.

## 7. 단계 (`contract.STAGES`) — 이름과 번호는 확정, 숫자는 초안

원소는 `{"stage", "name", "size", "height", "gen", "levels"}`다. `levels`는 배터리 수준을 뽑는 구간 `(낮은 값, 높은 값)`이다.

| 단계 | 이름 | 크기 | `gen` (평면 인자 + 가구) | `levels` |
|---|---|---|---|---|
| 1 | open16 | 16×16×4 | 문 2, 방 최소 16, 기둥 0.03, 가구 0.06 | (1.5, 1.5) |
| 2 | rooms16 | 16×16×4 | 문 3, 방 최소 7, 기둥 0.02, 가구 0.12 | (0.5, 1.5) |
| 3 | rooms32 | 32×32×6 | 문 2, 방 최소 9, 기둥 0.02, 가구 0.12 | (1.0, 1.5) |
| 4 | rooms32_tight | 32×32×6 | 3단계와 같다 | (0.25, 1.0) |

- 평면 인자는 배관 프로젝트의 1·2·3단계와 같다.
- 단계의 건물은 `building.stage_building(k, seed)`로만 만든다. 학습, 평가, 장면이 모두 이것을 쓴다.
- 학습용 표본: `env.stage_sampler(k)`가 `(rng) -> (Building, battery)`를 돌려준다. seed는 `TRAIN_SEED_RANGE`에서, 수준은 `levels` 구간에서 고르게 뽑는다.
- 단계를 더하면 5번부터 붙인다. 있는 번호의 뜻은 바꾸지 않는다.

## 8. 환경 `DroneExploreEnv` (`env.py`, dev1) — 확정 (상수 값만 초안)

```python
class DroneExploreEnv(gymnasium.Env):
    def __init__(self, sampler=None, *, shield: bool = False): ...
    def reset(self, *, seed=None, options=None) -> tuple[dict, dict]: ...
    def step(self, action: int) -> tuple[dict, float, bool, bool, dict]: ...
    def action_masks(self) -> np.ndarray: ...     # (N_ACTIONS,) bool
    def state(self) -> ExploreState: ...
```

### reset

- `options={"building": Building, "battery": int}`이면 그대로 쓴다. 없으면 `sampler(self.np_random)`으로 뽑는다. `sampler`가 없으면 `stage_sampler(2)`다.
- 출발점에서 센서를 한 번 잰다. 이때 드러난 칸의 `reveal_step`은 0이다.

### step — 순서가 약속이다

1. 마스크가 막은 행동이면 `ValueError`.
2. **착륙**이면: `terminated = True`, `success = True`, 보상 = `R_REVEAL × (출발 직후의 탐사율)`. 끝.
3. **이동**이면: 칸을 옮기고, 배터리를 1 줄이고, 걸음 수를 1 늘린다.
4. 센서를 잰다 (`reveal`). 새로 드러난 빈칸 수 `n`을 얻는다.
5. 귀환 거리(`dist_home`)를 갱신한다.
6. 보상 = `R_REVEAL × n ÷ n_reachable`. 이 값을 누적한다.
7. 배터리가 0이고 출발점이 아니면: `terminated = True`, `success = False`, `fail_reason = "battery_out"`, **보상에서 누적값 전체를 뺀다** (이 걸음의 것 포함). 그 판의 보상 합은 0이 된다.
8. `truncated`는 늘 `False`다. 스텝 상한이 없다.

- **한 판의 보상 합**: 착륙하면 `R_REVEAL × 탐사율`, 배터리가 다 되면 0. 즉 `R_REVEAL × 유효 탐사율`이다. 시험으로 고정한다.

### 마스크

- 이동 0~5: 옮겨 갈 칸이 건물 안이고 빈칸일 때만 가능.
- 착륙: 드론이 출발점에 있을 때만 가능.
- 배터리가 0이고 출발점에 있으면 착륙만 가능.
- `shield=True`면 이동에 조건을 하나 더한다: `battery − 1 ≥ dist_home[옮겨 갈 칸]`. 평가 때 "귀환을 보장한 정책"을 재는 데만 쓴다. **학습에는 쓰지 않는다.**
- **모든 행동이 막힌 마스크는 나오지 않는다.** 시험으로 확인한다.

### 관측

- `"map"`: `uint8 (MAP_CHANNELS, VIEW, VIEW)`. 채널 번호는 `3 × z + c`. `c`는 0 빈칸, 1 막힘, 2 모름. 조각의 `(i, j)`는 건물의 `(y, x) = (pos.y − 10 + i, pos.x − 10 + j)`다. **건물 밖과 건물에 없는 층(`z ≥ height`)은 세 채널 모두 0이다.**
- `"vec"`: `float32 (8,)`

  | 번호 | 값 |
  |---|---|
  | 0 | `battery ÷ BATTERY_NORM` |
  | 1 | `(start.z − pos.z) ÷ HEIGHT_MAX` |
  | 2 | `(start.y − pos.y) ÷ SIZE_MAX` |
  | 3 | `(start.x − pos.x) ÷ SIZE_MAX` |
  | 4 | `dist_home[pos] ÷ BATTERY_NORM` |
  | 5 | `(battery − dist_home[pos]) ÷ BATTERY_NORM` |
  | 6 | `pos.z ÷ (HEIGHT_MAX − 1)` |
  | 7 | 본 지도에서 모름이 아닌 칸의 비율 |

### info (reset과 모든 step)

`"success": bool`, `"fail_reason": str | None`, `"coverage": float`, `"battery": int`, `"dist_home": int`, `"new_free": int`, `"steps": int`

### 늘 성립해야 하는 것

- 드론이 있는 칸과 지나온 칸은 `K_FREE`다. 그래서 `dist_home[pos] ≥ 0`이다.
- `dist_home`은 `mapgen3d.bfs_distances3(passable(known), start)`와 같다.
- `known`에서 `K_FREE`인 칸은 실제 지도에서 `FREE`이고, `K_BLOCKED`인 칸은 `WALL`이다.
- 탐사율은 걸음마다 줄지 않고, 0 이상 1 이하다.

## 9. 정책과 한 판 굴리기 (`rollout.py`, 조율 세션) — 확정

```python
run_episode(env, policy, building, battery) -> EpisodeTrace
replay(env, building, battery, actions) -> EpisodeTrace     # 기록된 행동을 그대로 다시 굴린다
random_policy(seed) -> Policy                                # 마스크 안에서 무작위. 시험용
```

- 정책은 모두 `policy(obs, mask, state) -> int` 형태다. 평가와 녹화 코드는 SB3를 직접 import하지 않는다.
- **실제 지도가 필요한 정책**(지도를 아는 탐욕 탐사)은 `needs_truth = True` 속성과 `begin(building)` 메서드를 갖는다. `run_episode`는 그런 정책에만 판의 시작에 `begin`을 부른다. 다른 정책에는 실제 지도가 전달되지 않는다.
- 정책은 판 사이에 상태를 들고 가지 않는다. 무작위 정책의 난수는 만들 때 준 seed에서만 나온다.

### 이름과 지정 문자열

| 종류 | 형식 | 예 |
|---|---|---|
| 정책 | `random` \| `nearest` \| `gain` \| `gainlos` \| `oracle` \| `ppo:<run>:<pct>` \| `ppo+shield:<run>:<pct>` | `ppo:ppo_curr_32:100` |
| 건물 하나 | `fixture` \| `stage<k>:<seed>` \| `<size>x<height>:<seed>` | `stage4:3000000` |
| 건물 묶음 | `stage<k>` + seed 묶음(`eval`, `val`, `hyp`, `hypx`, `pre`) | `stage4`, `hyp` |
| 배터리 | `L<수준>` (기준 배터리의 배수) \| `B<걸음 수>` | `L0.25`, `B120` |
| 학습 run | `ppo_<설명>_<size>` | `ppo_smoke_16`, `ppo_curr_32` |
| 평가 기록 | `<run 또는 방법>[_p<pct 3자리>]_<묶음>_<seed 묶음>_L<수준 × 1000, 4자리>` | `nearest_stage4_hyp_L0250`, `ppo_curr_32_p100_stage4_hyp_L0250` |

- 해석기는 `drone_rl.evaluate`에 하나만 둔다: `make_policy(spec, seed=0)`, `parse_building(spec)`, `buildings(family, seedset)`, `parse_battery(spec, building)`. 장면 스크립트도 이것을 쓴다.

### 경로

| 함수 | 경로 |
|---|---|
| `OUTPUT_ROOT` | 환경 변수 `DRONE_RL_OUTPUT`, 없으면 본 작업 트리의 `outputs/` |
| `checkpoint_path(run, pct)` | `OUTPUT_ROOT/checkpoints/<run>/ckpt_p<pct 3자리>.zip` |
| `train_log_path(run)` | `OUTPUT_ROOT/logs/<run>/train.csv` |
| `eval_records_path(name)` | `OUTPUT_ROOT/eval/<name>/records.csv` |
| `exp_dir(name)` | `OUTPUT_ROOT/exp/<name>/` (예: `exp01_env-speed-and-3d-check`) |
| `scene_dir(name)` | `OUTPUT_ROOT/scenes/<name>/` |

## 10. 규칙 기반 탐사 (`frontier.py`, dev2) — 확정

아래 다섯 방법은 모두 `Policy`다. `make_policy`로 만든다.

**쓰는 값** (상태 `s`에서):

- `H = s.dist_home` (출발점에서 각 칸까지의 걸음 수)
- `P = bfs_distances3(passable(s.known), s.pos)` (드론에서 각 칸까지의 걸음 수)
- `b = s.battery`

**공통 귀환 규칙**:

1. 방법마다 후보 칸을 고른다. 후보 `c`는 `P[c] ≥ 1`, `H[c] ≥ 0`이고 **`P[c] + H[c] ≤ b`** 여야 한다. 못 가는 칸(−1)은 후보가 아니다.
2. 후보가 없으면 귀환한다. 출발점이면 착륙, 아니면 `H`가 1 작은 이웃으로 간다.
3. 후보가 있으면 방법의 점수가 가장 높은 `c*`를 고르고, `c*`로 가는 최단 길의 첫 걸음을 낸다.

**동점 규칙** — 확정:

- 점수가 같으면 `P[c]`가 작은 쪽, 그래도 같으면 `(z, y, x)`가 사전순으로 작은 쪽.
- 최단 길의 첫 걸음이 여럿이면 방향 번호가 작은 쪽.

| 방법 | 지정 문자열 | 후보 | 점수 |
|---|---|---|---|
| 무작위 이동 | `random` | 드론의 이웃 칸 `n` 가운데 `1 + H[n] ≤ b`인 것 | 무작위 (seed 고정) |
| 가까운 경계 | `nearest` | 경계 칸 | `−P[c]` |
| 이득 ÷ 거리 (가림 무시) | `gain` | 경계 칸 | `c`에서 `SENSOR_RADIUS` 안의 모름 칸 수 ÷ `P[c]` |
| 이득 ÷ 거리 (가림 계산) | `gainlos` | 경계 칸 | `c`에서 보일 모름 칸 수 ÷ `P[c]`. 5절의 표로 계산하되 모름 칸은 비친다고 보고, `K_BLOCKED`만 가린다 |
| 지도를 아는 탐욕 탐사 | `oracle` | 갈 수 있는 모든 빈칸 (실제 지도) | `c`에서 실제로 새로 드러날 빈칸 수 ÷ 실제 걸음 수. 0보다 큰 것만 |

- **경계 칸**: `K_FREE`인 칸 가운데 6방향 이웃(건물 안)에 `K_UNKNOWN`이 있는 칸. `frontier_cells(known) -> np.ndarray (M, 3)`가 `(z, y, x)` 사전순으로 돌려준다.
- `oracle`만 실제 지도를 쓴다. 걸음 수와 귀환 조건도 실제 지도의 최단 거리로 잰다.
- 드론이 선 칸은 경계 칸이 될 수 없다 (이웃이 모두 드러나 있다). 그래서 규칙 기반 탐사는 제자리에 머물지 않는다.
- **이 규칙이 귀환을 보장하는 이유**: 늘 `b ≥ H[pos]`가 유지된다. 후보로 한 걸음 가면 `H[새 칸] ≤ (P[c] − 1) + H[c] ≤ b − 1`이고, 귀환 중에는 `H`가 1씩 준다. 지도가 넓어지면 `H`는 줄기만 한다. 배터리가 0이 되면 `H[pos] = 0`, 곧 출발점이다.
- **규칙 기반 방법 네 가지(`oracle` 제외 셋과 `random`)는 반드시 돌아온다.** 귀환 성공률이 100%가 아니면 구현이 틀린 것이다.

## 11. 평가와 판정 (`evaluate.py`, dev2) — 서명은 확정, 판정 숫자는 초안

```python
evaluate(policy_spec, family, seedset, battery_spec, *, reps=1, name=None) -> list[EpisodeRecord]
save_records(records, name) / load_records(name) -> list[EpisodeRecord]
summarize(records) -> dict
paired_verdict(policy_records, rule_records, *, min_diff=0.03, alpha=0.05, conditions=None) -> dict
sign_test_p(n_pos, n_neg) -> float      # 양쪽 꼬리 정확 이항 검정
```

- `reps`: 같은 건물을 굴리는 횟수. 결정적 방법은 1이다. `random`만 여러 번 굴린다. `rep`번째 판의 정책은 `make_policy(spec, seed=building.seed * 1000 + rep)`로 만든다.
- `summarize`: 판 수, 귀환 성공률과 95% 신뢰구간(Wilson), 유효 탐사율 평균, 탐사율 평균, 돌아온 판만의 탐사율 평균, 걸음 수와 남은 배터리의 중앙값, 실패 내역(돌아오다 모자람 / 탐사하다 끊김).
- `conditions`: `{"headroom_ok": bool, "policy_return_ok": bool, "rule_return_ok": bool}`. 하나라도 `False`면 `verdict`는 `"undecidable"`이다. `None`이면 조건을 보지 않는다.
- `paired_verdict`: 같은 `seed`끼리 짝을 지어 `eff_coverage`의 차이(정책 − 규칙)를 본다. 돌려주는 값: `mean_policy`, `mean_rule`, `mean_diff`, `n_pos`, `n_neg`, `n_tie`, `p`, `verdict`. `verdict`는 `"supported"` \| `"rejected"` \| `"deferred"` \| `"undecidable"`다.
- 판정 규칙은 `docs/research/03.Experiments/EXP-03_rl-vs-frontier/00_실험_설계.md`의 10절과 같다. 숫자(`min_diff`, `alpha`)는 그 문서가 고정되면 여기 기본값을 맞춘다.
- 평가 때 PPO 정책은 가장 확률이 높은 행동을 고른다.

## 12. 학습 (`ppo.py`, dev1) — 서명은 확정, 설정은 초안

```python
class SmallCNN(BaseFeaturesExtractor): ...                 # map (MAP_CHANNELS, 21, 21) + vec (8,) -> 128
train(run, *, stages=(1, 2, 3, 4), total_steps, seed=0, n_envs=8) -> None
load_policy(path) -> Policy                                # 결정적 정책. SB3 import는 이 파일 안에서만
```

- 체크포인트를 `CHECKPOINT_PCTS`마다 `checkpoint_path(run, pct)`에 남긴다. 0%는 학습 전의 모델이다.
- 학습 기록을 `train_log_path(run)`에 `TRAIN_LOG_COLUMNS` 열로 남긴다.
- 커리큘럼: 승급 조건은 `PROMOTE_*` 상수, 섞는 비율은 `MIX_PREV`. 흐름은 `03-flows.md`의 "커리큘럼".
- 초안 설정: γ = 1.0, n_steps = 1024, batch = 256, n_epochs = 10, ent_coef = 0.01, 환경 8개, CPU, `torch.set_num_threads(4)`.

## 13. 화면 (`render.py`, `record.py`, `plots.py`, `viewer.py`, dev3) — 확정

```python
render.draw_top(building, known, cells, *, battery, battery0, cell_px=16) -> np.ndarray     # (h, w, 3) uint8
render.draw_layers(building, known, cells, *, cell_px=8) -> np.ndarray
record.known_at(trace, t) -> np.ndarray          # t걸음까지 드러난 지도. reveal_step에서 만든다
record.trace_frames(trace, *, view="top") -> list[np.ndarray]
record.side_by_side(traces, labels) -> list[np.ndarray]
record.write_gif(frames, path, *, fps=10) / record.write_still(frame, path)
plots.battery_curve(records_by_method) / plots.paired_bars(...) / plots.training_curve(run) / plots.margin_hist(...) / plots.height_hist(...)
viewer.build_payload(trace) -> dict              # 3D 화면이 읽는 JSON
```

- 입력은 `EpisodeTrace`다. 평가 기록에서 장면을 만들 때는 `rollout.replay`로 판을 다시 굴려 `EpisodeTrace`를 얻는다.
- 색: 모름은 회색, 빈칸은 밝게, 막힘은 어둡게, 드론이 지나온 길은 선으로, 출발점은 표식으로. 배터리 막대를 함께 그린다.
- 화면 없이 동작해야 한다.
- 3D 화면은 `127.0.0.1`에서만 연다.
