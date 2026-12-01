# dev1 지시문: 건물·센서·환경·학습

먼저 [`00-rules.md`](00-rules.md)를 읽는다. git 규칙, 소유권, 보고 형식이 거기 있다. 그다음 [`02-contracts.md`](02-contracts.md)를 읽는다. 여기 적힌 서명과 값은 모두 그 문서가 기준이다.

- 작업 폴더: `/Users/yunseobyuk/Documents/261130-rl-drone-exploration/.worktrees/dev1`
- 브랜치: `feat/env-train`
- 기준 문서: `docs/research/00.Background/problem-scope.md`, `docs/research/00.Background/rl-formulation.md`
- 그림: [`03-flows.md`](03-flows.md)의 2~6, 10, 11
- 시험: [`04-test-plan.md`](04-test-plan.md)의 `mapgen` 문 위치, `building`, `sensor`, `homing`, `env`, `ppo`
- 참고 코드 (선택. 읽을 수 있으면 복사하지 말고 다듬어서. 없어도 이 저장소의 문서만으로 만든다): 배관 저장소 `/Users/yunseobyuk/Documents/261125-rl-pipe-routing/src/pipe_rl/`의 `env3d.py`(마스킹, 조각 자르기), `ppo.py`(`SmallCNN`, 커리큘럼 콜백, 학습 기록)

**다른 두 세션이 환경을 기다린다.** 아래 순서를 지키고, 단계마다 병합 요청을 보낸다.

## 할 일

### 1. 센서 `src/drone_rl/sensor.py`

- `blockers(offset)`, `ray_table(radius)`, `visible(grid, pos, table)`, `reveal(grid, known, reveal_step, pos, step, table)`, `RayTable` (`02-contracts.md` 5절)
- `blockers`는 정수(또는 분수) 계산으로 정확히 구하고, `(dz, dy, dx)` 사전순으로 돌려준다. 실수 오차로 모서리를 지나는 경우가 흔들리면 안 된다.
- `ray_table`은 반경마다 한 번만 만든다 (`functools.lru_cache`). `EXP-01`은 반경 4, 6, 8을 쓴다.
- `reveal`은 새로 `K_FREE`가 된 칸의 `(M, 3)` 좌표를 돌려준다. 환경은 그 수를 `n`으로, 그 좌표를 `HomeField.update`에 쓴다.
- `visible`과 `reveal`은 걸음마다 불린다. 쌍 배열과 numpy로 한 번에 처리한다. 실제 지도를 반경만큼 벽으로 덧댄 배열을 건물마다 한 번 만들어 두면 경계 검사가 없어진다.
- dev2의 `gainlos`와 `oracle`이 `ray_table`과 `visible`을 쓴다(2-1b). 1-1을 병합하면 dev2가 풀린다.
- 조율 세션의 임시 검산: 반경 6칸에서 offset 925개(원점 포함), 쌍 6,978개, numpy로 한 자리에 약 63μs (`01-architecture.md` 6절).

### 2. 귀환 거리 `src/drone_rl/homing.py`

- `dist_field(known, src) -> np.ndarray`: 전체 BFS. 값은 `mapgen3d.bfs_distances3(passable(known), src)`와 같아야 한다.
- `HomeField`: `reset(known, start)`, `update(known, new_free_cells)`, 속성 `dist`. 새 빈칸이 생긴 걸음에서만 고친다. 새 빈칸에서 시작해 거리가 줄어드는 칸만 다시 퍼뜨린다.
- −1은 무한대로 다룬다. 새 빈칸이 거리 −1인 `K_FREE` 덩어리를 이을 수 있다 (`02-contracts.md` 4절).
- 걸음마다 전체 BFS를 다시 돌리지 않는다. `bfs_distances3`는 파이썬 반복문이라 32×32×6에서 한 번에 약 8ms다.

### 3. 환경 `src/drone_rl/env.py` → 규칙이 완성되면 **바로 병합 요청**

- `DroneExploreEnv`, `StageSampler` (`02-contracts.md` 7, 8절)
- `step`의 순서, 보상, 종료, 마스크, 관측, `observation_space`, `info`를 약속 그대로 구현한다. 순서가 약속이다.
- 생성자 인자 `sensor_radius`, `height_max`(측정 전용)와 `set_stage`도 이때 넣는다.
- 생성기(4번)가 없어도 된다. `contract.fixture_building()`과 `contract.parse_building()`으로 만든 건물을 돌려주는 시험용 sampler로 시험한다. `StageSampler`는 4번 뒤에 넣는다.
- `gymnasium`의 `check_env`는 쓰지 않는다. 마스크를 모르고 막힌 행동을 넣어 8절 1번의 `ValueError`와 부딪친다. 대신 env 시험 1번(공간 검사)을 쓴다.
- `state()`는 배열을 복사하지 않고 돌려준다.

### 4. 문 위치와 건물 생성기 `src/drone_rl/mapgen.py`, `src/drone_rl/building.py`

- `mapgen.generate_with_doors(size, seed, **plan_args) -> (Instance, 문 칸 배열)`. 문 칸은 `_cut_doors`가 뚫은 칸 가운데 `_place_pillars` 뒤에도 빈칸인 칸이다 (`02-contracts.md` 6절 1번).
- 뚫은 자리를 기록하려고 `_divide`와 `_cut_doors`에 기본값이 `None`인 기록 인자를 더해도 된다. 그 밖의 것은 고치지 않는다.
- **`mapgen.generate`의 출력은 한 칸도 바뀌면 안 된다.** 고치기 전에 평면 묶음의 해시를 구해 시험(`tests/test_mapgen.py`)에 적는다. 난수를 뽑는 순서와 횟수를 건드리지 않는다.
- 고친 내용을 `src/drone_rl/PROVENANCE.md`의 표에 한 줄로 적는다.
- `building.generate`, `building.stage_building` (`02-contracts.md` 6절). 만드는 순서, 후보 칸, 막대를 뽑는 순서와 늘이는 법, "가른다"의 정의, 다시 뽑기가 약속이다. 가구는 문 칸과 문 옆 칸을 지나지 않는다.
- `env.StageSampler(k, mix_prev)`도 여기서 넣는다 (7절).

### 5. `EXP-01` 측정 `scripts/measure_env.py` (조율 세션이 10절을 고정한 뒤, 0-7)

- 설계: `docs/research/03.Experiments/EXP-01_env-speed-and-3d-check/00_실험_설계.md`. **고정 상태 줄에 날짜와 커밋이 적혀 있는지 먼저 본다.** 적혀 있지 않으면 재지 않는다.
- 재는 것: 환경의 초당 걸음 수(무작위 정책 `rollout.random_policy`), 걸음 시간의 내역, 리셋 시간, 한 고도 가시율.
- 건물과 인자는 설계 문서 5절의 표를 따른다: 16×16×4는 2단계의 `gen`, 32×32×6과 32×32×8은 3단계의 `gen`에 `height`만 바꿔 `building.generate`를 직접 부른다. 밀도는 `furniture_density`, 문 위 벽 없음은 `lintel_depth=0`.
- 반경과 높이는 상수를 고치지 않고 `DroneExploreEnv(sensor_radius=..., height_max=...)`로 준다. 32×32×8은 `height_max=8`.
- 건물은 `PRE_SEEDS`만 쓴다. 결과는 `exp_dir("exp01_env-speed-and-3d-check")`에 설계 문서 9절의 파일 이름으로 남긴다.
- 속도 기준은 절대값(32×32×6에서 초당 500걸음)이다. 배관 환경과 비교하지 않는다.
- 보고에 설계 문서 10절의 어느 줄에 해당하는지 적는다. 숫자의 확정은 조율 세션이 한다.

### 6. 학습 `src/drone_rl/ppo.py`, `scripts/train_ppo.py` (1-3, 1-4가 병합되면 시작)

- `SmallCNN`, `train`, `load_policy` (`02-contracts.md` 12절)
- `MaskablePPO("MultiInputPolicy", ...)`, `normalize_images=False`.
- `load_policy`의 정책은 넘겨받은 마스크를 `predict(..., action_masks=mask, deterministic=True)`에 넘긴다.
- 커리큘럼 콜백: 승급 조건은 귀환 성공률과 유효 탐사율 **둘 다**다 (`03-flows.md` 11). `info["stage"]`가 현재 단계인 판만 센다. 창이 차야 판정하고, `stages`의 마지막 단계에서는 승급하지 않는다. 단계는 `env_method("set_stage", k, MIX_PREV)`로 바꾼다.
- 학습 기록과 체크포인트는 `contract`의 경로 함수와 열 이름으로 남긴다 (열의 정의는 3절).
- SB3와 torch는 이 파일 안에서만 import한다.

### 7. 학습 시험과 본 학습 (조율 세션이 숫자를 확정한 뒤)

- 16칸 학습 시험: 1 → 2단계 (`stages=(1, 2)`). 보고: 초당 step 수, 승급한 step, 검증 seed 50개의 2단계 귀환 성공률과 유효 탐사율, "일찍 착륙"에 머무는지.
- 본 학습: 1 → 2 → 3 → 4단계. 학습량과 기계는 조율 세션이 정해 준다.
- 검증은 dev2의 평가 도구로 잰다: `scripts/eval_policy.py --policy ppo:<run>:<pct> --family stage<k> --seeds val --battery L<수준>`을 그 단계 `levels`의 세 수준(2단계 `L0.5`, `L1.0`, `L1.5` / 4단계 `L0.25`, `L0.625`, `L1.0`)에서 돌려 평균한다 (`02-contracts.md` 7절).
- 체크포인트는 검증 seed로만 고른다: 4단계 세 수준의 유효 탐사율 평균이 가장 높은 것. 같으면 pct가 큰 쪽.

## 하지 말 것

- `contract.py`, `rollout.py`, `pyproject.toml`을 직접 고치지 않는다 (필요하면 조율 세션에 요청).
- `core.py`, `core3d.py`, `mapgen3d.py`, `astar3d.py`를 고치지 않는다.
- 규칙 기반 탐사, 평가, 그림 코드를 만들지 않는다 (dev2, dev3 담당).
- 학습에 귀환 보장 마스크(`shield=True`)를 쓰지 않는다.
- 가설 판정 seed와 평가 seed의 건물로 무엇을 고르거나 조정하지 않는다.
