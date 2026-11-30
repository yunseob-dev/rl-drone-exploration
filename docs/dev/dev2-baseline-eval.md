# dev2 지시문: 기준선·평가·판정

먼저 [`00-rules.md`](00-rules.md)를 읽는다. git 규칙, 소유권, 보고 형식이 거기 있다. 그다음 [`02-contracts.md`](02-contracts.md)를 읽는다. 여기 적힌 서명과 값은 모두 그 문서가 기준이다.

- 작업 폴더: `/Users/yunseobyuk/Documents/261130-rl-drone-exploration/.worktrees/dev2`
- 브랜치: `feat/baseline-eval`
- 기준 문서: `docs/research/00.Background/rl-formulation.md`의 "기준선", `docs/research/00.Background/research-definition.md`의 "주 지표"와 "가설"
- 그림: [`03-flows.md`](03-flows.md)의 7, 8, 9
- 시험: [`04-test-plan.md`](04-test-plan.md)의 `frontier`, `evaluate`
- 참고 코드 (복사하지 말고 다듬어서): 배관 저장소 `/Users/yunseobyuk/Documents/261125-rl-pipe-routing/src/pipe_rl/evaluate.py`(지정 문자열 해석, 기록 저장, 요약, 짝 비교)

환경(dev1)이 병합되기 전에는 손으로 만든 `ExploreState`와, 약속을 따르는 가짜 환경으로 개발하고 시험한다.

## 할 일

### 1. 규칙 기반 탐사 `src/drone_rl/frontier.py`

- `frontier_cells(known)`, 공통 귀환 규칙, 다섯 방법 (`02-contracts.md` 10절)
- 걸음 수는 `mapgen3d.bfs_distances3(passable(known), src)`로 잰다.
- **동점 규칙을 약속 그대로 구현한다.** 같은 건물에서 두 번 굴렸을 때 판이 달라지면 안 된다.
- 정책은 판 사이에 상태를 들고 가지 않는다. 매 걸음 목표를 다시 고른다.
- `oracle`만 실제 지도를 쓴다. `needs_truth = True`와 `begin(building)`을 갖는다. 건물마다 "칸마다 거기서 보이는 빈칸" 표를 `begin`에서 한 번 만들어 두면 걸음마다의 점수 계산이 빨라진다.
- 다른 네 방법은 `ExploreState`만 읽는다. `Building`을 인자로 받지 않는다.
- 가장 중요한 시험: **네 방법이 반드시 돌아온다.** 하나라도 `battery_out`이 나오면 구현이 틀린 것이다.

### 2. 평가 도구 `src/drone_rl/evaluate.py`

- 지정 문자열 해석기: `make_policy`, `parse_building`, `buildings`, `parse_battery` (`02-contracts.md` 9절). 해석기는 여기 하나만 둔다.
- `evaluate`, `save_records`, `load_records`, `summarize`, `paired_verdict`, `sign_test_p` (`02-contracts.md` 11절)
- `ppo:`로 시작하는 정책은 `drone_rl.ppo.load_policy`를 함수 안에서 늦게 import한다. 규칙 기반 평가는 torch 없이 돌아야 한다.
- `ppo+shield:`는 같은 모델을 `DroneExploreEnv(shield=True)`에서 굴린다.
- `sign_test_p`는 `math.comb`로 구한다. scipy를 쓰지 않는다.

### 3. 통합과 스크립트 (환경이 병합된 뒤)

- 가짜 환경을 진짜로 바꿔 통합 시험을 돌린다.
- `scripts/eval_policy.py --policy <지정> --family stage4 --seeds hyp --battery L0.25`
- `scripts/eval_summary.py <기록 이름> ...`: 요약 표를 출력한다.
- 평가 기록 이름은 약속의 규칙을 따른다.

### 4. `EXP-02` 측정 `scripts/measure_headroom.py` (관문 1 뒤)

- 설계: `docs/research/03.Experiments/EXP-02_baseline-headroom/00_실험_설계.md`
- 건물은 `PRE_SEEDS`만 쓴다. 결과는 `exp_dir("exp02_baseline-headroom")`에 남긴다.
- 먼저 `C_BATTERY`를 잰다: 건물마다 `nearest`를 배터리 제한 없이 굴려 탐사율 95%에 이른 뒤 돌아올 때까지의 걸음 수 ÷ `floor_cells`. 200개의 중앙값과 흩어짐(사분위)을 보고한다.
- 그다음 배터리 수준 7개 × 방법 5개를 굴린다.
- 단계 1~4의 학습 배터리 구간에서 `nearest`의 유효 탐사율 평균도 잰다 (승급 기준을 채우는 데 쓴다).
- 보고에 설계 문서 10절의 어느 줄에 해당하는지 적는다. 숫자의 확정은 조율 세션이 한다.

### 5. `EXP-03` 판정 `scripts/verdict.py` (관문 4 뒤)

- 설계: `docs/research/03.Experiments/EXP-03_rl-vs-frontier/00_실험_설계.md`. **고정된 뒤의 판정 기준을 그대로 쓴다.**
- 가설 판정 seed 200개에서 설계 문서 4절의 묶음을 굴린다. **한 번만 잰다.**
- `paired_verdict`의 결과를 `verdict.json`으로 남긴다.
- 판정이 `deferred`면 조율 세션에 알린다. 추가 표본을 쓸지는 조율 세션이 정한다.

## 하지 말 것

- `contract.py`, `rollout.py`, `pyproject.toml`을 직접 고치지 않는다 (필요하면 조율 세션에 요청).
- 건물 생성기, 센서, 환경, 그림을 만들지 않는다 (dev1, dev3 담당). 환경의 규칙을 `frontier.py` 안에 다시 구현하지 않는다.
- 규칙 기반 탐사를 약하게 만들지 않는다. 더 강하게 만들 방법이 보이면 조율 세션에 알린다. 비교 상대는 가장 강한 쪽이어야 한다.
- 가설 판정 seed로 무엇을 고르거나 조정하지 않는다. 배터리 수준과 센서 반경은 `PRE_SEEDS`로만 고른다.
- 결과를 본 뒤 판정 기준을 고치지 않는다.
