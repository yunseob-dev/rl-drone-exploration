# dev1 지시문: 건물·센서·환경·학습

먼저 [`00-rules.md`](00-rules.md)를 읽는다. git 규칙, 소유권, 보고 형식이 거기 있다. 그다음 [`02-contracts.md`](02-contracts.md)를 읽는다. 여기 적힌 서명과 값은 모두 그 문서가 기준이다.

- 작업 폴더: `/Users/yunseobyuk/Documents/261130-rl-drone-exploration/.worktrees/dev1`
- 브랜치: `feat/env-train`
- 기준 문서: `docs/research/00.Background/problem-scope.md`, `docs/research/00.Background/rl-formulation.md`
- 그림: [`03-flows.md`](03-flows.md)의 2~6, 10, 11
- 시험: [`04-test-plan.md`](04-test-plan.md)의 `mapgen` 문 위치, `building`, `sensor`, `homing`, `env`, `ppo`
- 참고 코드 (복사하지 말고 다듬어서): 배관 저장소 `/Users/yunseobyuk/Documents/261125-rl-pipe-routing/src/pipe_rl/`의 `env3d.py`(마스킹, 조각 자르기), `ppo.py`(`SmallCNN`, 커리큘럼 콜백, 학습 기록)

**다른 두 세션이 환경을 기다린다.** 아래 순서를 지키고, 단계마다 병합 요청을 보낸다.

## 할 일

### 1. 센서 `src/drone_rl/sensor.py`

- `blockers(offset)`, `ray_table(radius)`, `visible(grid, pos, table)`, `reveal(grid, known, reveal_step, pos, step, table)` (`02-contracts.md` 5절)
- `blockers`는 정수(또는 분수) 계산으로 정확히 구한다. 실수 오차로 모서리를 지나는 경우가 흔들리면 안 된다.
- `ray_table`은 한 번만 만든다 (`functools.lru_cache`).
- `visible`과 `reveal`은 걸음마다 불린다. 쌍 배열과 numpy로 한 번에 처리한다. 실제 지도를 반경만큼 벽으로 덧댄 배열을 건물마다 한 번 만들어 두면 경계 검사가 없어진다.
- 조율 세션의 임시 검산: 반경 6칸에서 offset 925개, 쌍 6,978개, numpy로 한 자리에 약 63μs (`01-architecture.md` 6절).

### 2. 귀환 거리 `src/drone_rl/homing.py`

- `dist_field(known, src) -> np.ndarray`: 전체 BFS. 값은 `mapgen3d.bfs_distances3(passable(known), src)`와 같아야 한다.
- `HomeField`: `reset(known, start)`, `update(known, new_free_cells)`, 속성 `dist`. 새 빈칸이 생긴 걸음에서만 고친다. 새 빈칸에서 시작해 거리가 줄어드는 칸만 다시 퍼뜨린다.
- 걸음마다 전체 BFS를 다시 돌리지 않는다. `bfs_distances3`는 파이썬 반복문이라 32×32×6에서 느리다.

### 3. 환경 `src/drone_rl/env.py` → 규칙이 완성되면 **바로 병합 요청**

- `DroneExploreEnv`, `stage_sampler(k)` (`02-contracts.md` 7, 8절)
- `step`의 순서, 보상, 종료, 마스크, 관측, `info`를 약속 그대로 구현한다. 순서가 약속이다.
- 생성기(4번)가 없어도 된다. `contract.fixture_building()`과 `contract.parse_building()`으로 만든 건물로 시험한다. `stage_sampler`는 4번 뒤에 넣는다.
- `state()`는 배열을 복사하지 않고 돌려준다.

### 4. 문 위치와 건물 생성기 `src/drone_rl/mapgen.py`, `src/drone_rl/building.py`

- `mapgen.generate_with_doors(size, seed, **plan_args) -> (Instance, 문 칸 배열)`: 벽을 세우고 문을 뚫는 자리에서 벽 선을 기록한다. 문 칸은 그 선 위의 빈칸이다.
- **`mapgen.generate`의 출력은 한 칸도 바뀌면 안 된다.** 고치기 전에 평면 묶음의 해시를 구해 시험에 적는다. 난수를 뽑는 순서를 건드리지 않는다.
- 고친 내용을 `src/drone_rl/PROVENANCE.md`에 적는다.
- `building.generate`, `building.stage_building` (`02-contracts.md` 6절). 만드는 순서가 약속이다.
- 가구가 공간을 가르는지의 검사는 `mapgen3d._place_bars`의 방식을 참고한다 (놓아 보고, 갈 수 있는 빈칸이 그대로인지 확인).

### 5. `EXP-01` 측정 `scripts/measure_env.py`

- 설계: `docs/research/03.Experiments/EXP-01_env-speed-and-3d-check/00_실험_설계.md`
- 재는 것: 환경의 초당 걸음 수(무작위 정책), 걸음 시간의 내역, 리셋 시간, 한 고도 가시율.
- 건물은 `PRE_SEEDS`만 쓴다. 결과는 `exp_dir("exp01_env-speed-and-3d-check")`에 CSV로 남긴다.
- 보고에 설계 문서 10절의 어느 줄에 해당하는지 적는다. 숫자의 확정은 조율 세션이 한다.

### 6. 학습 `src/drone_rl/ppo.py`, `scripts/train_ppo.py` (3번이 병합되면 시작)

- `SmallCNN`, `train`, `load_policy` (`02-contracts.md` 12절)
- `MaskablePPO("MultiInputPolicy", ...)`, `normalize_images=False`.
- 커리큘럼 콜백: 승급 조건은 귀환 성공률과 유효 탐사율 **둘 다**다 (`03-flows.md` 11).
- 학습 기록과 체크포인트는 `contract`의 경로 함수와 열 이름으로 남긴다.
- SB3와 torch는 이 파일 안에서만 import한다.

### 7. 학습 시험과 본 학습 (조율 세션이 숫자를 확정한 뒤)

- 16칸 학습 시험: 1 → 2단계. 보고: 초당 step 수, 승급한 step, 검증 seed 50개의 귀환 성공률과 유효 탐사율, "일찍 착륙"에 머무는지.
- 본 학습: 1 → 2 → 3 → 4단계. 학습량과 기계는 조율 세션이 정해 준다.
- 체크포인트는 검증 seed로만 고른다.

## 하지 말 것

- `contract.py`, `rollout.py`, `pyproject.toml`을 직접 고치지 않는다 (필요하면 조율 세션에 요청).
- `core.py`, `core3d.py`, `mapgen3d.py`, `astar3d.py`를 고치지 않는다.
- 규칙 기반 탐사, 평가, 그림 코드를 만들지 않는다 (dev2, dev3 담당).
- 학습에 귀환 보장 마스크(`shield=True`)를 쓰지 않는다.
- 가설 판정 seed와 평가 seed의 건물로 무엇을 고르거나 조정하지 않는다.
