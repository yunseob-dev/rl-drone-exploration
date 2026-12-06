# rl-drone-exploration

배터리 제약 드론의 미지 건물 3D 탐사 강화학습 프로젝트. 처음 여는 세션은 [`HANDOFF.md`](HANDOFF.md)를 먼저 읽는다.

**2026-12-01 이후 이어 받는 세션은 [`docs/dev/handoff/261201_first-training-results.md`](docs/dev/handoff/261201_first-training-results.md)를 먼저 읽는다** (첫 학습 결과, 산출물 위치, 다음에 정할 것). 작업 브랜치는 `develop`이다.

`HANDOFF.md`는 2026-11-30 시점의 기록이라 고치지 않는다 (2026-12-04, 12-06 공개 전 정리로 로컬 경로, 사적인 인용, 소속 정보만 지웠다). 그 문서가 이 저장소의 `docs/plan/00-index.md`라고 부르는 것은 지금 `docs/research/STATUS.md`다. 그 밖의 `docs/plan/` 경로는 배관 저장소의 문서를 가리킨다.

## Research References

- **Research-docs root:** `docs/research`
- 현황: `docs/research/STATUS.md`
- 과정 문서(개발 규칙, 세션 지시문, 작업 폴더)는 `docs/dev/`에 둔다. `docs/research/04.Actions/`는 만들지 않는다.

## 개발 세션

- 개발 세션은 [`docs/dev/00-rules.md`](docs/dev/00-rules.md)를 먼저 읽고, 자기 지시문(`docs/dev/dev1-env-train.md`, `dev2-baseline-eval.md`, `dev3-viz.md`)을 읽는다.
- 코드를 쓰기 전에 공통 약속 [`docs/dev/02-contracts.md`](docs/dev/02-contracts.md)를 읽는다.
- 조율 세션(`drone-orch`)은 기능을 구현하지 않는다. 공통 약속 코드와 병합, 문서만 맡는다.

## 문서 규칙

- **정의 문서가 현재 값의 기준이다.** `docs/research/00.Background/`의 문서는 줄마다 확정 / 초안 / 미정을 표시한다. 값이 바뀌면 이 문서를 고친다.
- **결정의 이유는 `02.Decisions/`에 쓴다.** 결정 하나에 문서 한 장이다. 정의 문서의 확정 줄에서 그 문서를 링크한다. 결정을 바꿀 때는 새 문서를 쓰고, 어느 문서를 대체하는지 적는다.
- **판정 기준은 측정 전에 고정한다.** `03.Experiments/EXP-NN_*/00_실험_설계.md`에 쓰고 측정 전에 커밋한다. 결과를 본 뒤에는 고치지 않는다.
- **진행 현황과 열린 결정은 `STATUS.md`에만 둔다.**
- 측정한 값, 추론, 기억에 근거한 것을 구분해 적는다.
