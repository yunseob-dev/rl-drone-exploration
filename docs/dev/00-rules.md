# 병렬 개발 규칙

조율 세션 `drone-orch`와 개발 세션 3개(`drone-dev1`, `drone-dev2`, `drone-dev3`)가 함께 지키는 규칙이다.

- **무엇을 만드는가**의 기준은 `docs/research/00.Background/`다 (연구 정의서, 문제 범위, RL 문제 정의).
- **어떻게 나눠 만드는가**의 기준은 이 폴더(`docs/dev/`)다.
- 둘이 다르면 개발을 멈추고 조율 세션에 알린다. 개발 세션이 스스로 고르지 않는다.

## 이 폴더의 문서

| # | 문서 | 내용 | 언제 읽나 |
|---|---|---|---|
| 1 | `00-rules.md` | 세션, git, 파일 소유권, 보고와 병합 | 모든 세션이 먼저 |
| 2 | [`01-architecture.md`](01-architecture.md) | 모듈 지도, 의존 방향, 클래스 다이어그램 | 모든 세션 |
| 3 | [`02-contracts.md`](02-contracts.md) | **공통 약속.** 자료형, 함수 서명, 관측 형식, 기록 열, 경로 | 모든 세션. 코드를 쓰기 전에 |
| 4 | [`03-flows.md`](03-flows.md) | 플로우차트, 시퀀스 다이어그램, 상태 다이어그램 | 자기 모듈이 나오는 그림 |
| 5 | [`04-test-plan.md`](04-test-plan.md) | 모듈별 시험, 지켜야 할 불변식, 완료의 정의 | 시험을 쓰기 전에 |
| 6 | [`05-work-plan.md`](05-work-plan.md) | 작업 순서, 의존 관계, 관문 | 모든 세션 |
| 7 | [`dev1-env-train.md`](dev1-env-train.md) | dev1 지시문 | dev1 |
| 8 | [`dev2-baseline-eval.md`](dev2-baseline-eval.md) | dev2 지시문 | dev2 |
| 9 | [`dev3-viz.md`](dev3-viz.md) | dev3 지시문 | dev3 |

표시의 뜻: **확정**은 바꾸려면 조율 세션에 요청해야 하는 것이다. **초안**은 측정 뒤에 조율 세션이 확정하는 숫자다. 초안 숫자는 코드에 직접 쓰지 않고 `contract.py`의 상수나 단계 정의에서 읽는다.

## 세션과 브랜치

모든 세션은 **Claude Code 클라우드 세션**이다. 세션마다 자기 컨테이너에 저장소를 따로 받아 쓴다. 컨테이너끼리는 파일을 나누지 않으므로, 세션 사이에 오가는 것은 모두 git(`origin`)과 세션 메시지다.

| 세션 | 줄기 | 브랜치 | 지시문 |
|---|---|---|---|
| drone-dev1 | 건물·센서·환경·학습 | `feat/env-train` | `docs/dev/dev1-env-train.md` |
| drone-dev2 | 기준선·평가·판정 | `feat/baseline-eval` | `docs/dev/dev2-baseline-eval.md` |
| drone-dev3 | 화면·장면·그래프 | `feat/viz` | `docs/dev/dev3-viz.md` |
| drone-orch | 조율·병합·공통 약속 | `develop` | 이 문서 |
| drone-train-s0 | 32칸 본 학습 `ppo_curr_32`, 체크포인트 고르기, 관문 4 측정 | `feat/train-s0` | 조율 세션의 첫 메시지 ([[21.parallel-training-sessions]]) |
| drone-train-s1 | 학습 seed 반복 `ppo_curr_32_s1` | `feat/train-s1` | 같다 |

- 개발 세션은 조율 세션이 만든다. 저장소 `yunseob-dev/rl-drone-exploration`의 `develop`에서 시작해 자기 브랜치를 만들고, 첫 메시지로 지시문을 읽게 한다. 조율 세션의 세션 ID를 첫 메시지에 적는다.
- 컨테이너는 쉬면 회수된다. **커밋하고 push하지 않은 것은 사라진다.** 작업 단위마다 커밋하고 자기 브랜치에 push한다.
- **조율 세션은 기능을 구현하지 않는다.** 공통 약속 코드(`contract.py`, `rollout.py`, `fake_env.py`)와 `pyproject.toml`만 쓴다. 이것은 세션들이 서로 맞물리게 하는 약속이지 기능이 아니다.
- `develop`이 통합 브랜치다. `main`에는 정리된 상태만 둔다. `main` 병합은 사용자가 정한 때에 조율 세션이 한다.

## git 규칙 (개발 세션)

- 자기 브랜치에서만 커밋한다. 다른 브랜치로 `checkout`하거나 `switch`하지 않는다.
- **push는 자기 브랜치에만 한다**: `git push -u origin <자기 브랜치>`. `develop`, `main`, 다른 세션의 브랜치에는 push하지 않는다. rebase와 force push를 하지 않는다.
- `develop` 병합은 조율 세션만 한다.
- 조율 세션이 `develop`이 갱신됐다고 알리면 `git fetch origin develop && git merge --no-edit origin/develop`으로 받는다.
- 커밋 메시지: 타입은 영어(`feat`, `fix`, `test`, `docs`, `refactor`, `chore`), 본문은 한국어. **Claude 관련 문구(`Co-Authored-By: Claude`, "Generated with Claude Code", 세션 링크)를 넣지 않는다.**
- **커밋 작성자는 사용자 계정이다.** 세션을 시작하면 저장소에서 `git config user.name yunseob-dev`와 `git config user.email ysyoukk@gmail.com`, `git config commit.gpgsign false`를 먼저 실행한다 ([[23.commit-author-is-user]]). 작성자가 `Claude <noreply@anthropic.com>`인 커밋은 push하지 않는다.
- 커밋은 작게, 자주 한다. 시험이 통과하는 상태로만 커밋한다.
- PR은 열지 않는다. 병합 요청은 세션 메시지로 한다.

## 파일 소유권

| 파일 | 소유 | 비고 |
|---|---|---|
| `src/drone_rl/contract.py`, `src/drone_rl/rollout.py`, `src/drone_rl/fake_env.py`, `src/drone_rl/__init__.py` | 조율 세션 | 공통 약속. 바꿀 것이 있으면 메시지로 요청한다. `fake_env.py`는 환경이 병합되기 전에 쓰는 가짜 환경이다 |
| `src/drone_rl/PROVENANCE.md` | 조율 세션 | 복사한 모듈의 출처. dev1은 `mapgen.py`를 바꾼 내용을 적는 줄만 더한다 |
| `pyproject.toml`, `uv.lock`, `.gitignore`, `CLAUDE.md`, `README.md`, `HANDOFF.md` | 조율 세션 | 새 패키지가 필요하면 요청한다 (`uv.lock` 충돌 방지) |
| `outputs/checkpoints/`, `outputs/logs/` | dev1 | 학습 산출물. 단 `ppo_curr_32`는 drone-train-s0, `ppo_curr_32_s1`은 drone-train-s1 (코드는 고치지 않는다) |
| `outputs/eval/`, `outputs/exp/exp02_*`, `outputs/exp/exp03_*` | dev2 | 평가 기록, `EXP-02`·`EXP-03` 결과 |
| `outputs/exp/exp01_*` | dev1 | `EXP-01` 결과 |
| `outputs/scenes/` | dev3 | 장면, 그래프 |
| `docs/research/`, `docs/dev/00~05-*.md`, `docs/dev/dev*-*.md`, `docs/dev/review/`, `scripts/progress.py` | 조율 세션 | — |
| `docs/dev/dev1/`, `docs/dev/dev2/`, `docs/dev/dev3/` | 각 세션 | 세션의 작업 문서(DESIGN, PLAN, TASK, DECISIONS, 보고) |
| `src/drone_rl/core.py`, `core3d.py`, `astar3d.py`, `mapgen3d.py` | **동결** | 배관 저장소에서 복사한 것. 고치지 않는다 |
| `src/drone_rl/mapgen.py` | dev1 | 복사한 것. 문 위치를 돌려주는 함수 `generate_with_doors` 하나와, 그것을 위해 `_divide`·`_cut_doors`에 기본값이 `None`인 기록 인자만 더한다 (`02-contracts.md` 6절). 기존 `generate`의 출력과 난수 순서는 바뀌면 안 된다 |
| `src/drone_rl/building.py`, `sensor.py`, `homing.py`, `env.py`, `ppo.py` | dev1 | — |
| `scripts/train_ppo.py`, `scripts/measure_env.py`, `scripts/exp01_*.py` | dev1 | `measure_env.py`와 `exp01_*.py`는 `EXP-01`의 측정 스크립트 |
| `src/drone_rl/frontier.py`, `evaluate.py` | dev2 | — |
| `scripts/eval_policy.py`, `scripts/eval_summary.py`, `scripts/measure_headroom.py`, `scripts/verdict.py` | dev2 | `measure_headroom.py`는 `EXP-02`, `verdict.py`는 `EXP-03` |
| `src/drone_rl/render.py`, `record.py`, `plots.py`, `viewer.py`, `viewer_page.html` | dev3 | — |
| `scripts/scene*.py`, `scripts/scene_graphs.py`, `scripts/viewer.py`, `scripts/record_viewer.py` | dev3 | — |
| `tests/test_<모듈>.py` | 모듈 소유 세션 | 이름이 겹치지 않게 한다 |
| `tests/test_contract.py`, `tests/test_rollout.py`, `tests/test_copied_modules.py`, `tests/test_progress.py` | 조율 세션 | — |

- **동결**: 고쳐야 할 이유가 생기면 고치기 전에 조율 세션에 요청한다. 고치면 `src/drone_rl/PROVENANCE.md`에 적는다.
- 다른 세션의 파일을 고쳐야 하면 고치지 말고 그 세션이나 조율 세션에 요청한다.
- 복사한 모듈의 것을 가져다 쓰는 것(import)은 된다.

## 지켜야 할 것 (모든 세션)

1. **`contract.py`의 상수, 자료형, 서명을 그대로 쓴다.** 같은 뜻의 것을 자기 모듈에 다시 정의하지 않는다.
2. **숫자를 코드에 직접 쓰지 않는다.** 센서 반경, 건물 높이, 보상 상수, 정규화 상수는 `contract`에서 읽는다. 측정에서 다른 값을 잴 때는 상수를 고치지 않고 환경과 정책의 `sensor_radius`, `height_max` 인자를 쓴다.
3. **난수는 넘겨받은 생성기로만 뽑는다.** `np.random.default_rng(...)`를 인자 없이 만들지 않는다. 전역 난수(`np.random.seed`, `random.random`)를 쓰지 않는다.
4. **같은 입력이면 같은 출력이어야 한다.** 생성기, 센서, 환경, 규칙 기반 탐사 모두. 동점일 때의 규칙은 `02-contracts.md`에 있다.
5. **규칙 기반 탐사는 드론이 본 지도만 쓴다.** 실제 지도를 읽는 것은 "지도를 아는 탐욕 탐사" 하나뿐이다.
6. **평가 건물 묶음을 용도 밖으로 쓰지 않는다.** 고를 때는 검증 seed만, 가설 판정 seed와 평가 seed는 고르기가 끝난 모델로 한 번만 잰다.
7. **화면 없이 동작해야 한다.** 그림과 GIF는 창을 띄우지 않고 파일로 만든다.
8. **흉내 낸 것을 실제라고 쓰지 않는다.** 코드 주석과 화면 글자에서도 "LiDAR를 흉내 낸 시선 계산"이라고 쓴다.

## 산출물 (`outputs/`, git으로 추적한다)

- 세션마다 컨테이너가 따로라서, 산출물은 git으로만 다른 세션에 건너간다. 그래서 `outputs/`를 추적한다 ([[15.cloud-sessions-and-tracked-outputs]], 결정 08을 대체).
- 경로는 `contract`의 함수로만 만든다. `OUTPUT_ROOT`는 그 세션의 저장소 안 `outputs/`다.
- 산출물을 만든 세션이 자기 브랜치에 커밋해 병합 요청에 넣는다. 다른 세션은 `develop`을 받아 쓴다.
- **학습, 측정, 평가, 장면에서 만든 것은 모두 추적한다.** 시험 학습(`ppo_smoke_*`)의 체크포인트도 넣는다. 나중에 로컬에서 같은 결과를 다시 만들고 맞춰 보기 위해서다 ([[16.track-all-artifacts]]). 확인용 그림(`dev3_check`)은 넣지 않는다 ([[27.untrack-dev-check-pictures]]). 시험(`pytest`)이 `tmp_path`에 만드는 파일은 넣지 않는다.
- **재현 기록**: 학습 run, 측정, 평가 기록, 장면 폴더마다 `contract.write_run_meta(폴더, **인자)`로 `meta.json`을 남긴다. 커밋, 변경 여부(`dirty`), 실행 명령, seed와 인자, 패키지 버전, CPU 수, 시각이 들어간다. **`dirty`가 `true`인 상태로 잰 결과는 쓰지 않는다** (커밋한 코드로 다시 잰다).
- 오래 걸리는 학습은 체크포인트가 생길 때마다(`CHECKPOINT_PCTS`) 체크포인트, 학습 기록, `meta.json`을 커밋하고 push한다. 컨테이너가 회수돼도 남게 한다.
- 파일 하나가 90MB를 넘으면 커밋하지 말고 조율 세션에 알린다 (GitHub 한도 100MB).
- 실험의 결과 CSV와 그림은 조율 세션이 실험 폴더로도 복사해 결과 문서와 함께 둔다 (`docs/research/03.Experiments/EXP-NN_*/`).

| 산출물 | 경로 함수 | 만드는 세션 → 쓰는 세션 |
|---|---|---|
| 체크포인트 | `checkpoint_path(run, pct)` | dev1 → dev2, dev3 |
| 학습 기록 CSV | `train_log_path(run)` | dev1 → dev3 |
| 평가 기록 CSV | `eval_records_path(name)` | dev2 → dev3 |
| 실험 측정 결과 | `exp_dir(name)` | dev1, dev2 → 조율 세션 |
| 영상 장면 | `scene_dir(name)` | dev3 |

이름 규칙은 `02-contracts.md`의 "이름과 지정 문자열"에 있다.

## 연산 자원

- 세션마다 자기 컨테이너다: CPU 4개, 메모리 약 15GB (2026-12-01 조율 세션 컨테이너에서 확인). 세션끼리 CPU를 나누지 않는다.
- **오래 걸리는 학습은 dev1만** 돌린다. `torch.set_num_threads(2)`, 환경 4개로 시작한다 (`02-contracts.md` 12절).
- 컨테이너가 쉬면 회수되므로, 오래 걸리는 학습은 체크포인트(`CHECKPOINT_PCTS`)마다 커밋하고 push한다. 학습 중에도 세션을 비워 두지 않는다.
- 측정값(속도)은 어느 컨테이너에서 쟀는지(`nproc`, 메모리)를 함께 보고한다.

## 연산 자원

- 맥북 M3 8코어. **오래 걸리는 학습은 dev1만** 돌린다. `torch.set_num_threads(4)` 이하.
- 학습은 동시에 하나만. dev2의 측정과 시험은 학습이 도는 동안 4코어 이하로 돌린다.
- 본 학습을 클라우드에서 돌릴지는 `EXP-01`의 속도를 보고 조율 세션이 사용자와 정한다.

## 보고와 병합

- 작업 단위가 끝나면 `uv run pytest -q`가 전부 통과하는지 확인하고 커밋해 자기 브랜치에 push한 뒤, 조율 세션에 세션 메시지(`send_message`, 조율 세션 ID는 첫 메시지에 있다)를 보낸다.
- 보고 형식 (간결체: 군말 없이, 기술 용어·경로·수치·부정어는 그대로):

  ```
  병합 요청: <브랜치> <커밋 해시>
  한 일: …
  시험: N passed
  소유 밖 파일 변경: 없음 (있으면 무엇을 왜)
  약속과 다른 점 / 조율 세션에 요청: … (없으면 없음)
  측정값: … (있으면. 어느 기계, 어느 seed 묶음인지)
  ```

- 조율 세션은 병합 전에 아래를 확인한다.
  1. `git fetch origin <브랜치>` 뒤 `git diff --stat develop...origin/<브랜치>`로 소유 파일만 바뀌었는지 본다.
  2. 동결 파일과 `contract.py`가 그대로인지 본다.
  3. `--no-ff`로 병합한다.
  4. `develop`에서 `uv run pytest -q`를 다시 돌린다. 깨지면 병합을 되돌리고 돌려보낸다.
  5. `develop`을 push하고, 세 세션에 갱신됐다고 메시지로 알린다.
- 병합 흐름의 그림은 `03-flows.md`의 "병합 요청"에 있다.
- **사용자가 직접 보는 결과물(3D 화면, 영상 장면)은 병합 전에 사용자 확인을 받는다.**
- `develop` push는 조율 세션이 한다. `main`은 사용자 확인을 받고 한다.
- 막히면 혼자 오래 붙잡지 말고 조율 세션에 메시지로 묻는다. 30분 넘게 같은 문제에 머물면 묻는다.
- 사용자에게 직접 확인받을 일은 조율 세션을 거친다.

## 약속을 바꾸는 절차

1. 개발 세션이 조율 세션에 요청한다: 무엇을, 왜, 누가 영향을 받는지.
2. 조율 세션이 `02-contracts.md`와 `contract.py`를 함께 고치고 `tests/test_contract.py`를 돌린다.
3. 연구 정의가 바뀌는 것이면(관측 형식, 보상, 지표, 판정 기준) 사용자에게 올린다. `docs/research/`의 정의 문서를 고치고, 이유를 결정 문서로 쓴다.
4. `develop`에 올리고 세 세션에 알린다.

- **관측 형식(`HEIGHT_MAX`, `VIEW`, `VEC_DIM`, `02-contracts.md` 8절의 관측)과 건물 생성기는 본 학습을 시작한 뒤에는 바꾸지 않는다.** 바꾸면 체크포인트와 이미 잰 결과를 쓸 수 없다.
- **`EXP-03`의 판정 기준은 고정한 뒤에는 바꾸지 않는다.**

## 진행률 측정

조율 세션이 `git fetch origin && uv run python scripts/progress.py`로 진행률을 잰다. 읽기만 하는 스크립트다.

- 코드 항목: `develop`에 병합되고 시험이 있으면 100%, 세션 브랜치(`origin`)에 push되고 시험이 있으면 60%, 시험 없이 push면 30%. 재기 전에 `git fetch origin`을 한다.
- 시험 파일은 `tests/test_<모듈>.py` 이름으로 찾는다 (`mapgen.py`의 문 위치 시험은 `tests/test_mapgen.py`).
- 측정 항목: `exp_dir(name)`에 결과 CSV가 있는지.
- 학습 항목: 학습 기록 CSV의 단계별 최고 귀환 성공률 ÷ 80%.
- 평가·장면 항목: 평가 기록의 건물 수, 장면 폴더(`scene_dir`의 `scene*`와 `graphs`)의 gif·png·mp4 파일 수. 확인용 폴더 `scene_dir("dev3_check")`는 세지 않는다.
