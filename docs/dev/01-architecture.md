# 아키텍처

패키지 `drone_rl`의 모듈이 무엇을 맡고 서로 어떻게 기대는지 적는다. 서명과 값의 약속은 [`02-contracts.md`](02-contracts.md), 실행 순서는 [`03-flows.md`](03-flows.md)에 있다.

## 1. 설계 원칙

| # | 원칙 | 뜻 |
|---|---|---|
| 1 | 실제 지도와 드론이 본 지도를 가른다 | 실제 지도(`Building.grid`)는 환경과 생성기만 읽는다. 정책과 규칙 기반 탐사는 `ExploreState`만 받는다. 예외는 "지도를 아는 탐욕 탐사" 하나다 |
| 2 | 정책은 모두 같은 형태다 | `policy(obs, mask, state) -> action`. 무작위, 규칙 기반, PPO가 같은 형태라서 평가와 녹화 코드는 무엇을 굴리는지 모른다 |
| 3 | 약속은 한 곳에 있다 | 상수, 자료형, 경로, 기록 열은 `contract.py`에만 둔다. 다른 모듈은 가져다 쓴다 |
| 4 | 의존은 한 방향이다 | 아래 2절의 그림에서 화살표는 아래에서 위로만 간다. 서로 기대는 모듈을 만들지 않는다 |
| 5 | 결정적이다 | 같은 건물, 같은 배터리, 같은 정책이면 같은 판이 나온다. 그래서 기록에는 행동만 남기고 장면은 다시 굴려 만든다 |
| 6 | 기록이 세션을 잇는다 | 세션 사이에 오가는 것은 파일이다. 체크포인트(dev1 → dev2, dev3), 평가 기록 CSV(dev2 → dev3) |
| 7 | 무거운 의존은 가둔다 | SB3와 torch는 `ppo.py`에서만 import한다. plotly는 `viewer.py`에서만, pygame은 `render.py`에서만 |

## 2. 모듈 지도

```mermaid
flowchart BT
    subgraph copied["복사한 모듈 (동결)"]
        core["core.py<br/>2D 좌표, FREE/WALL"]
        core3d["core3d.py<br/>3D 좌표, 6방향"]
        mapgen3d["mapgen3d.py<br/>bfs_distances3"]
        astar3d["astar3d.py<br/>최단 경로 (쓰지 않음)"]
    end

    subgraph orch["조율 세션"]
        contract["contract.py<br/>상수, 자료형, 경로, 단계"]
        rollout["rollout.py<br/>한 판 굴리기, 다시 굴리기"]
        fake_env["fake_env.py<br/>가짜 환경 (시험용)"]
    end

    subgraph dev1["dev1"]
        mapgen["mapgen.py<br/>바닥 평면 (복사본 + 문 위치)"]
        building["building.py<br/>건물 생성"]
        sensor["sensor.py<br/>시선 계산"]
        homing["homing.py<br/>귀환 거리"]
        env["env.py<br/>DroneExploreEnv"]
        ppo["ppo.py<br/>SmallCNN, 학습, 정책 불러오기"]
    end

    subgraph dev2["dev2"]
        frontier["frontier.py<br/>규칙 기반 탐사"]
        evaluate["evaluate.py<br/>평가, 요약, 판정"]
    end

    subgraph dev3["dev3"]
        render["render.py<br/>그림"]
        record["record.py<br/>프레임, GIF"]
        plots["plots.py<br/>그래프"]
        viewer["viewer.py<br/>3D 화면"]
    end

    core --> core3d
    core --> mapgen
    core3d --> mapgen3d
    mapgen --> mapgen3d
    core --> astar3d
    core3d --> astar3d
    core --> contract
    core3d --> contract
    mapgen3d --> contract
    contract --> rollout
    contract --> fake_env
    contract --> building
    mapgen --> building
    contract --> sensor
    contract --> homing
    building --> env
    sensor --> env
    homing --> env
    env --> ppo
    contract --> frontier
    mapgen3d --> frontier
    sensor --> frontier
    building --> evaluate
    rollout --> evaluate
    frontier --> evaluate
    env --> evaluate
    ppo -.->|"늦은 import"| evaluate
    contract --> render
    render --> record
    rollout --> record
    contract --> plots
    evaluate -.->|"늦은 import (summarize)"| plots
    record --> viewer
```

- 화살표 `A --> B`는 "B가 A를 가져다 쓴다"는 뜻이다.
- `evaluate`는 `ppo`를 함수 안에서 늦게 import한다. 지정 문자열이 `ppo:`로 시작할 때만 부른다. 그래서 규칙 기반 평가는 torch 없이도 돈다.
- `frontier`가 `sensor`를 쓰는 것은 `ray_table`(가림 표)과 `visible`뿐이다. `gainlos`(표)와 `oracle`(`visible`)의 점수 계산에 쓴다. 시선 계산을 다시 구현하지 않는다.
- 기록에서 장면을 만들 때는 **장면 스크립트**가 `rollout.replay(..., expect=기록)`로 판을 다시 굴려 `EpisodeTrace`를 `record`에 넘긴다. `record`는 trace만 받고 환경을 import하지 않는다.
- `mapgen.py`는 복사본이지만 dev1이 문 위치 함수를 더하므로 dev1 상자에 둔다. `generate`의 출력은 바뀌지 않는다.
- `astar3d`는 쓰지 않는다. 규칙 기반 탐사의 첫 걸음은 `02-contracts.md` 10절의 BFS 규칙으로만 고른다 (`astar3d.solve`는 동점 규칙이 달라 첫 걸음이 달라질 수 있다).
- `fake_env`는 환경이 병합되기 전의 시험에서 `env` 대신 쓴다. 제품 코드는 import하지 않는다.

## 3. 모듈별 책임

| 모듈 | 소유 | 하는 일 | 하지 않는 일 |
|---|---|---|---|
| `contract.py` | 조율 | 상수, `Building`·`ExploreState`·`EpisodeTrace`·`EpisodeRecord`, 단계 정의, 경로, 시험용 건물, `passable`, `battery_for` | 생성, 센서, 길 찾기 같은 계산 |
| `rollout.py` | 조율 | 정책으로 한 판을 굴려 `EpisodeTrace`를 만든다. 기록된 행동으로 다시 굴린다 | 요약, 저장 |
| `mapgen.py` | dev1 (복사본) | 바닥 평면. 문 칸을 함께 돌려주는 함수 하나와 그것을 위한 기록 인자를 더한다 | 높이 방향 구조 |
| `building.py` | dev1 | 평면을 높이로 올리고 문 위 벽, 선반, 책상, 보를 놓는다. 단계별 건물 | 배터리 정하기 (`contract.battery_for`) |
| `sensor.py` | dev1 | 가림 표를 만들고, 드론 자리에서 보이는 칸을 드러낸다 | 지도 기억을 들고 있기 (환경이 들고 있다) |
| `homing.py` | dev1 | 출발점까지의 걸음 수를 지도가 바뀔 때마다 갱신한다 | 경계 찾기 |
| `env.py` | dev1 | 한 판의 규칙 전체: 이동, 배터리, 센서 호출, 보상, 종료, 마스크, 관측 | 그림 그리기, 기록 저장 |
| `ppo.py` | dev1 | 신경망, 학습, 커리큘럼, 체크포인트, 학습 기록, 정책 불러오기 | 평가 |
| `frontier.py` | dev2 | 규칙 기반 탐사 다섯 가지 | 환경 규칙을 다시 구현하기 |
| `evaluate.py` | dev2 | 지정 문자열 해석, 묶음 평가, 기록 저장·읽기, 요약, 짝 비교와 판정 | 그림 |
| `fake_env.py` | 조율 | 약속을 따르는 가짜 환경 (센서는 이웃 6칸만). 환경 병합 전의 시험용 | 학습 |
| `render.py` | dev3 | 한 순간의 그림 (위에서 본 지도, 층별 그림, 배터리 막대, 프레임 글자) | 판 굴리기 |
| `record.py` | dev3 | `EpisodeTrace`를 프레임과 GIF로 | 그래프 |
| `plots.py` | dev3 | 기록 CSV를 그래프로 | 판정 계산 (`evaluate.paired_verdict`의 값을 그대로 그린다) |
| `viewer.py` | dev3 | 한 판을 3D로 돌려 보는 로컬 화면 | 평가 |

## 4. 클래스 다이어그램

```mermaid
classDiagram
    class Building {
        +ndarray grid
        +Cell3 start
        +int seed
        +dict params
        +int size
        +int height
        +int n_reachable
        +int floor_cells
    }

    class RayTable {
        +int radius
        +ndarray offsets
        +ndarray pair_target
        +ndarray pair_blocker
    }

    class HomeField {
        +ndarray dist
        +reset(known, start)
        +update(known, new_free_cells)
    }

    class ExploreState {
        +ndarray known
        +ndarray reveal_step
        +ndarray dist_home
        +Cell3 pos
        +Cell3 start
        +int battery
        +int battery0
        +int steps
    }

    class DroneExploreEnv {
        +Dict observation_space
        +Discrete action_space
        +bool shield
        +reset(seed, options) tuple
        +step(action) tuple
        +action_masks() ndarray
        +state() ExploreState
        +set_stage(k, mix_prev)
    }

    class Policy {
        <<interface>>
        +call(obs, mask, state) int
    }

    class RandomPolicy
    class NearestFrontier
    class GainFrontier {
        +bool los
    }
    class OraclePolicy {
        +bool needs_truth
        +begin(building)
    }
    class PPOPolicy {
        +model
    }

    class EpisodeTrace {
        +Building building
        +int battery0
        +list actions
        +list cells
        +list rewards
        +list coverage
        +list battery
        +list dist_home
        +ndarray reveal_step
        +bool success
        +str fail_reason
    }

    class EpisodeRecord {
        +str method
        +str family
        +int seed
        +float level
        +bool success
        +float coverage
        +float eff_coverage
        +list actions
        +to_row() dict
        +from_row(row) EpisodeRecord
    }

    class SmallCNN {
        +forward(obs) Tensor
    }

    class CurriculumCallback {
        +int stage
        +deque recent
        +on_episode_end(info)
        +maybe_promote()
    }

    DroneExploreEnv --> Building : 한 판에 하나
    DroneExploreEnv --> RayTable : 센서
    DroneExploreEnv --> HomeField : 귀환 거리
    DroneExploreEnv ..> ExploreState : state 호출이 만든다
    Policy <|.. RandomPolicy
    Policy <|.. NearestFrontier
    Policy <|.. GainFrontier
    Policy <|.. OraclePolicy
    Policy <|.. PPOPolicy
    Policy ..> ExploreState : 읽는다
    OraclePolicy ..> Building : begin에서만 받는다
    PPOPolicy --> SmallCNN : 모델 안에
    EpisodeTrace --> Building
    EpisodeRecord ..> EpisodeTrace : 요약한 한 줄
    CurriculumCallback ..> DroneExploreEnv : set_stage로 표본 단계를 바꾼다
```

- `Policy`는 클래스가 아니라 호출 형태의 약속이다. 그림의 다섯 구현은 함수나 클로저로 만들어도 된다.
- `OraclePolicy`만 `Building`을 받는다. 나머지 정책으로 가는 선에 `Building`이 없다는 것이 이 그림의 요점이다.
- `ExploreState`는 환경이 들고 있는 배열을 그대로 가리킨다(복사하지 않는다). **정책은 이 배열을 고치지 않는다.**

## 5. 한 판의 자료 흐름

```mermaid
flowchart LR
    B["Building<br/>실제 지도, 출발점"] --> E["DroneExploreEnv"]
    BAT["battery<br/>battery_for(building, level)"] --> E
    E -->|"obs, mask"| P["Policy"]
    E -->|"ExploreState<br/>(실제 지도 없음)"| P
    P -->|"action"| E
    E -->|"reward, info"| R["rollout.run_episode"]
    R --> T["EpisodeTrace"]
    T --> EV["evaluate<br/>EpisodeRecord 한 줄"]
    EV --> CSV[("records.csv")]
    CSV --> PL["plots<br/>그래프"]
    CSV -->|"actions"| RP["rollout.replay"]
    RP --> T2["EpisodeTrace"]
    T2 --> REC["record<br/>프레임, GIF"]
    T2 --> V["viewer<br/>3D 화면"]
```

## 6. 설계에서 고른 것과 그 이유

| # | 고른 것 | 고르지 않은 것 | 이유 |
|---|---|---|---|
| 1 | 건물 생성을 새 모듈 `building.py`로 | 복사한 `mapgen3d.py`를 고친다 | `mapgen3d`는 배관용(시작·목표, 스텝 상한 검사)이다. 고치면 복사본의 출처가 흐려진다. `bfs_distances3`만 가져다 쓴다 |
| 2 | 문 칸을 생성기가 돌려준다 | 완성된 평면에서 문을 찾아낸다 | 찾아내는 규칙은 기둥이나 좁은 방에서 틀릴 수 있다. 생성기는 어디에 문을 뚫었는지 안다 |
| 3 | 가림을 미리 계산한 표로 | 걸음마다 선을 따라가며 계산 | 임시 검산에서 표 방식의 보이는 칸 계산이 한 번에 약 63μs였다 (아래 "임시 검산") |
| 4 | 기준 배터리를 바닥 칸 수에 비례하게 | 건물마다 경계 탐사를 끝까지 돌려 잰다 | 학습 중에는 판마다 새 건물이다. 경계 탐사를 돌리면 리셋이 느려진다 |
| 5 | 기록에 행동만 남긴다 | 걸음마다의 지도를 남긴다 | 판이 결정적이라 다시 굴리면 같은 판이 나온다. CSV가 작게 유지된다 |
| 6 | 드러난 걸음(`reveal_step`) 배열 하나 | 걸음마다 지도를 복사해 쌓는다 | 배열 하나로 어느 걸음의 지도든 만들 수 있다 |
| 7 | 귀환 보장을 환경의 선택 사항(`shield`)으로 | 정책을 감싸는 래퍼 | 마스크는 환경이 만든다. 같은 모델을 `shield`만 켜고 꺼서 잴 수 있다 |
| 8 | 규칙 기반 탐사가 매 걸음 목표를 다시 고른다 | 목표에 닿을 때까지 유지한다 | 더 강한 쪽을 상대로 삼는다. 상태를 들고 가지 않아 결정적이다 |

### 임시 검산 (조율 세션, 2026-11-30)

- 대상: `02-contracts.md` 5절의 가림 규칙.
- 조건: 맥북, 임시 스크립트(저장소 밖), 무작위 격자 6×14×14 300개와 6×32×32 하나.
- 확인한 것:
  - 반경 6칸에서 대상 offset은 925개, (대상, 가리는 칸) 쌍은 6,978개, 한 대상에 가리는 칸은 최대 20개다.
  - 5절의 예시 다섯 줄이 정의대로 계산한 값과 같다.
  - 보이는 빈칸 17,131개가 모두 드론 칸과 6방향으로 이어져 있었다.
  - numpy로 한 자리의 보이는 칸을 구하는 데 약 63μs가 걸렸다.
- 확인하지 않은 것: 환경 한 걸음 전체의 시간(지도 갱신, 귀환 거리, 관측 만들기 포함), 실제 건물에서의 성질. `EXP-01`에서 잰다.
- 이 스크립트는 프로젝트 코드가 아니다. dev1은 `sensor.py`를 새로 쓰고 같은 시험을 `tests/test_sensor.py`에 넣는다.
