# 복사해 온 모듈

아래 5개 파일은 배관 경로 프로젝트 `yunseob-dev/rl-pipe-routing`의 `develop` 브랜치, 커밋 `77e9515`(2026-11-29)의 `src/pipe_rl/`에서 그대로 복사했다. 복사할 때 내용은 바꾸지 않았다.

| 파일 | 내용 | 이 저장소에서 쓸 곳 |
|---|---|---|
| `core.py` | 2D 좌표·방향·자료형, 비용 상수 | 다른 모듈이 의존 |
| `core3d.py` | 3D 좌표·방향(6방향)·자료형 | 다른 모듈이 의존 |
| `mapgen.py` | 방·복도 건물 평면 생성기 | 건물 한 층의 평면 |
| `mapgen3d.py` | 평면 위에 높이를 쌓고 보·덕트 막대를 놓는 생성기 | `bfs_distances3`(걸음 수의 기준)만 가져다 쓴다. 건물은 새 모듈 `building.py`가 만든다 |
| `astar3d.py` | 3D A* (길이 + 꺾임 비용) | 쓰지 않는다. 규칙 기반 탐사의 첫 걸음은 `docs/dev/02-contracts.md` 10절의 BFS 규칙으로 고른다 (`solve`는 동점 규칙이 달라 첫 걸음이 달라질 수 있다) |

- 파일 안의 "Owner: rlpipe-dev…", `docs/dev/00-rules.md` 같은 말은 원래 저장소의 것이다. 이 저장소의 규칙이 아니다.
- `core.py`에는 배관 프로젝트용 항목(보상 상수, 실패 유형, 체크포인트 경로 등)이 남아 있다. 고치지 않고 그대로 둔다. 이 프로젝트의 상수와 자료형은 `contract.py`에 둔다 (2026-11-30, `docs/dev/00-rules.md`의 "파일 소유권").
- `mapgen.py`에는 문 칸을 함께 돌려주는 함수 `generate_with_doors`와, 그것을 위해 `_divide`·`_cut_doors`에 기본값이 `None`인 기록 인자를 더할 예정이다 (dev1). 기존 `generate`의 출력과 난수 순서는 바뀌지 않아야 한다. 더하면 아래 표에 적는다.
- 고칠 때는 아래 표에 무엇을 바꿨는지 적는다.

| 날짜 | 파일 | 바꾼 것 | 누가 |
|---|---|---|---|
| 2026-12-01 | `mapgen.py` | `_cut_doors`·`_divide`에 기본값 `None`인 기록 인자 `record`를 더하고, 문 칸을 함께 돌려주는 `generate_with_doors`를 더했다. `generate`의 출력과 난수 순서는 그대로다 (`tests/test_mapgen.py`의 해시) | drone-dev1 |
