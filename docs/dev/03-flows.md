# 흐름

실행 순서를 그림으로 적는다. 값과 서명의 약속은 [`02-contracts.md`](02-contracts.md)가 기준이다. 그림과 약속이 다르면 약속이 맞다.

| # | 그림 | 종류 | 주로 보는 세션 |
|---|---|---|---|
| 1 | 한 판의 상태 | 상태 다이어그램 | 모두 |
| 2 | 환경 리셋 | 플로우차트 | dev1 |
| 3 | 환경 한 걸음 | 플로우차트 | dev1 |
| 4 | 한 걸음의 호출 순서 | 시퀀스 다이어그램 | dev1 |
| 5 | 센서: 가림 표와 드러내기 | 플로우차트 | dev1 |
| 6 | 건물 생성 | 플로우차트 | dev1 |
| 7 | 규칙 기반 탐사의 한 걸음 | 플로우차트 | dev2 |
| 8 | 묶음 평가 | 시퀀스 다이어그램 | dev2 |
| 9 | 가설 판정 | 플로우차트 | dev2 |
| 10 | 학습 | 시퀀스 다이어그램 | dev1 |
| 11 | 커리큘럼 | 상태 다이어그램 | dev1 |
| 12 | 장면 만들기 | 시퀀스 다이어그램 | dev3 |
| 13 | 병합 요청 | 시퀀스 다이어그램 | 모두 |
| 14 | 측정에서 영상까지 | 플로우차트 | 모두 |

## 1. 한 판의 상태

```mermaid
stateDiagram-v2
    [*] --> AtStart : reset, 출발점에서 센서 한 번
    AtStart --> Flying : 이동
    AtStart --> Landed : 착륙
    AtStart --> BatteryOut : 이동 뒤 배터리 0 (배터리 1로 출발)
    Flying --> Flying : 이동, 배터리 남음
    Flying --> AtStart : 출발점으로 이동, 배터리 남음
    Flying --> BatteryOut : 이동 뒤 배터리 0, 출발점 아님
    Flying --> AtStartEmpty : 출발점으로 이동, 배터리 0
    AtStartEmpty --> Landed : 착륙만 가능
    Landed --> [*] : success, 보상 합 = R_REVEAL x 탐사율
    BatteryOut --> [*] : battery_out, 보상 합 = 0
```

- `AtStartEmpty`는 출발점에 배터리 0으로 닿은 상태다. 마스크가 착륙만 남긴다.
- `truncated`로 끝나는 길은 없다.

## 2. 환경 리셋

```mermaid
flowchart TD
    A["reset(seed, options)"] --> B{"options에 building이 있는가"}
    B -->|"있음"| C["building, battery = options"]
    B -->|"없음"| D["building, battery = sampler(np_random)"]
    C --> E["known = 모두 K_UNKNOWN<br/>reveal_step = 모두 -1"]
    D --> E
    E --> F["pos = building.start<br/>steps = 0, 누적 보상 = 0"]
    F --> G["reveal(grid, known, reveal_step, pos, step=0)"]
    G --> H["HomeField.reset(known, start)"]
    H --> I["coverage0 = 드러난 빈칸 수 / n_reachable"]
    I --> J["obs, info 만들기"]
    J --> K["return obs, info"]
```

## 3. 환경 한 걸음

```mermaid
flowchart TD
    A["step(action)"] --> B{"mask[action]인가"}
    B -->|"아님"| X["ValueError"]
    B -->|"맞음"| C{"action == A_LAND인가"}
    C -->|"착륙"| L["reward = R_REVEAL x coverage0<br/>terminated = True, success = True"]
    C -->|"이동"| D["pos = neighbor(pos, action)<br/>battery -= 1, steps += 1"]
    D --> E["new = reveal(grid, known, reveal_step, pos, steps)<br/>n = len(new)"]
    E --> F{"n이 0보다 큰가"}
    F -->|"예"| G["HomeField.update(known, new)"]
    F -->|"아니오"| H["귀환 거리 그대로"]
    G --> I["r = R_REVEAL x n / n_reachable<br/>누적 += r"]
    H --> I
    I --> J{"battery == 0이고<br/>pos != start인가"}
    J -->|"예"| K["reward = r - 누적<br/>terminated = True<br/>fail_reason = battery_out"]
    J -->|"아니오"| M["reward = r<br/>terminated = False"]
    L --> N["obs, info 만들기"]
    K --> N
    M --> N
    N --> O["return obs, reward, terminated, False, info"]
```

- 배터리가 다 됐을 때 빼는 "누적"에는 이 걸음의 `r`이 들어 있다. 그래서 그 판의 보상 합이 정확히 0이다.

## 4. 한 걸음의 호출 순서

```mermaid
sequenceDiagram
    participant R as rollout.run_episode
    participant P as Policy
    participant E as DroneExploreEnv
    participant S as sensor
    participant H as HomeField

    R->>E: action_masks()
    E-->>R: mask
    R->>E: state()
    E-->>R: ExploreState
    R->>P: policy(obs, mask, state)
    P-->>R: action
    R->>E: step(action)
    E->>E: 칸 옮기기, 배터리 1 줄이기
    E->>S: reveal(grid, known, reveal_step, pos, steps)
    S-->>E: 새로 드러난 빈칸 좌표 (M, 3)
    opt 새 빈칸이 있음 (M > 0)
        E->>H: update(known, 새 빈칸 좌표)
        H-->>E: dist_home 갱신
    end
    E->>E: 보상, 종료 판정, 관측 만들기
    E-->>R: obs, reward, terminated, truncated, info
    R->>R: 걸음 기록 (칸, 보상, 탐사율, 배터리, 귀환 거리)
```

- `run_episode`는 판의 시작에 정책이 `needs_truth`를 가졌을 때만 `policy.begin(building)`을 부른다.
- 정책 판단 시간은 `policy(...)` 호출만 잰다.

## 5. 센서: 가림 표와 드러내기

```mermaid
flowchart TD
    subgraph once["한 번만 (ray_table)"]
        A["반경 안의 모든 offset 나열<br/>dz² + dy² + dx² ≤ R²"] --> B["offset마다 blockers 계산<br/>선분에 닿는 칸, 양 끝 제외"]
        B --> C["쌍 배열로 펴기<br/>pair_target, pair_blocker"]
    end

    subgraph each["걸음마다 (reveal)"]
        D["pos 둘레의 실제 지도를<br/>R칸씩 벽으로 덧댄 배열에서 읽기"] --> E["쌍마다: 가리는 칸이 벽인가"]
        E --> F["대상마다: 벽인 가리는 칸이<br/>하나도 없으면 보임"]
        F --> G["보이는 칸 중 건물 안이고<br/>known이 K_UNKNOWN인 칸 고르기"]
        G --> H["known에 K_FREE 또는 K_BLOCKED 쓰기<br/>reveal_step에 step 쓰기"]
        H --> I["return 새로 K_FREE가 된 칸의 좌표 (M, 3)"]
    end

    C --> D
```

## 6. 건물 생성

```mermaid
flowchart TD
    A["generate(size, seed, height, 인자)"] --> B["plan, doors = mapgen.generate_with_doors(size, seed, 평면 인자)"]
    B --> C["grid = 평면을 height층으로 쌓기"]
    C --> D["문 칸에서 z ≥ height − lintel_depth인 칸 막기"]
    D --> E["가구 난수 = default_rng([seed, 7])<br/>start = (0, plan.start.y, plan.start.x)<br/>후보 칸 목록 (문, 문 옆, 출발점 기둥 제외)"]
    E --> F["다시 뽑은 횟수 = 0"]
    F --> G["막대 뽑기: 자리, 방향, 종류 (이 순서)"]
    G --> H{"놓아도 되는가<br/>길이 3 이상,<br/>기둥을 통째로 안 막음,<br/>공간을 안 가름"}
    H -->|"예"| I["grid에 막대 놓기"]
    H -->|"아니오"| J["버리기"]
    I --> K{"발자국이 목표 밀도에 닿았는가"}
    J --> K
    K -->|"아니오"| G
    K -->|"예"| M["building = finish_building(grid, start, seed, params)"]
    M --> N{"n_reachable이 50 이상인가"}
    N -->|"예"| O["return building"]
    N -->|"아니오"| P{"다시 뽑은 횟수가 20보다 작은가"}
    P -->|"예"| Q["가구만 지우고 다시 뽑은 횟수 += 1<br/>(가구 난수는 이어서 쓴다)"]
    Q --> G
    P -->|"아니오"| R["RuntimeError"]
```

- 막대를 뽑는 시도에는 상한을 둔다(목표 칸 수의 50배). 상한에 닿으면 그때까지 놓인 것으로 넘어간다.
- 처음 한 번에 더해 다시 뽑기를 20번까지 한다. 후보 칸, 늘이는 법, "가른다"의 정의는 `02-contracts.md` 6절에 있다.

## 7. 규칙 기반 탐사의 한 걸음

```mermaid
flowchart TD
    A["policy(obs, mask, state)"] --> B["H = state.dist_home<br/>P = bfs_distances3(passable(known), pos)<br/>b = state.battery"]
    B --> C["방법의 후보 칸 구하기<br/>(nearest, gain, gainlos: 경계 칸)"]
    C --> D["후보 거르기<br/>P[c] ≥ 1 이고 P[c] + H[c] ≤ b"]
    D --> E{"남은 후보가 있는가"}
    E -->|"없음"| F{"pos == start인가"}
    F -->|"예"| G["return A_LAND"]
    F -->|"아니오"| I["return H가 1 작은 이웃으로 가는 방향<br/>동점이면 방향 번호가 작은 쪽"]
    E -->|"있음"| J["점수가 가장 높은 c* 고르기<br/>동점: P가 작은 쪽, 그다음 (z, y, x) 사전순"]
    J --> K["T = bfs_distances3(passable(known), c*)"]
    K --> L["return T가 1 작은 이웃으로 가는 방향<br/>동점이면 방향 번호가 작은 쪽"]
```

- `oracle`은 `P`, `H`, **`T`**, 후보, 점수를 모두 실제 지도(`passable` 대신 `building.grid`)로 계산한다. 흐름은 같다. `T`를 본 지도로 계산하면 `c*`에 닿는 길이 없어 멈춘다.
- `random`은 후보가 이웃 칸이다(`mask[d]`가 참이고 `H[n] ≥ 0`, `1 + H[n] ≤ b`). 걸러진 후보 가운데 하나를 방향 번호 순서에서 `rng.integers`로 고르고, 그 방향을 바로 낸다(K 상자를 거치지 않는다).
- `P`와 `T`는 `bfs_distances3`와 같은 값을 내는 다른 구현으로 구해도 된다.

## 8. 묶음 평가

```mermaid
sequenceDiagram
    participant C as scripts/eval_policy.py
    participant V as evaluate
    participant B as building
    participant R as rollout
    participant E as DroneExploreEnv
    participant F as records.csv

    C->>V: evaluate(policy_spec, family, seedset, battery_spec, reps)
    V->>V: 결정적 방법과 ppo면 make_policy(policy_spec) 한 번
    V->>E: DroneExploreEnv(shield = 지정 문자열이 ppo+shield인가)
    V->>B: buildings(family, seedset)
    B-->>V: Building 목록 (seed 순서)
    loop 건물마다
        V->>V: battery, level = parse_battery(battery_spec, building)
        loop rep = 0 .. reps − 1
            opt 정책이 random
                V->>V: make_policy(policy_spec, seed = building.seed × 1000 + rep)
            end
            V->>R: run_episode(env, policy, building, battery)
            R-->>V: EpisodeTrace
            V->>V: EpisodeRecord 한 줄 만들기
        end
    end
    V->>F: save_records(records, name 또는 record_name(...))
    V-->>C: records
    C->>V: summarize(records)
    V-->>C: 요약 dict
```

## 9. 가설 판정

```mermaid
flowchart TD
    A["paired_verdict(정책 기록, 규칙 기록, conditions)"] --> V0{"입력이 맞는가<br/>family, level, 반경이 하나,<br/>rep 0, seed 집합이 같음"}
    V0 -->|"아니오"| VE["ValueError"]
    V0 -->|"예"| B{"conditions에 False가 없는가<br/>넘을 여지 5%p 이상,<br/>정책 검증 귀환 성공률 80% 이상,<br/>규칙 귀환 성공률 100%"}
    B -->|"아니오"| U["undecidable"]
    B -->|"예"| C["같은 seed끼리 짝짓기<br/>d = 정책 eff_coverage - 규칙 eff_coverage"]
    C --> D["mean_diff = d의 평균<br/>n_pos, n_neg, n_tie 세기<br/>p = sign_test_p(n_pos, n_neg)"]
    D --> E{"mean_diff가 0 이하인가"}
    E -->|"예"| RJ["rejected"]
    E -->|"아니오"| F{"mean_diff가 min_diff 이상이고<br/>n_pos > n_neg이고<br/>p가 alpha보다 작은가"}
    F -->|"예"| SP["supported"]
    F -->|"아니오"| DF["deferred"]
```

- 숫자(`min_diff = 0.03`, `alpha = 0.05`, 조건의 5%p와 80%)는 초안이다. `EXP-03`의 설계 문서가 고정되면 그 값을 쓴다.
- 판정의 조건은 `paired_verdict(..., conditions={...})`로 넘긴다. 함수가 스스로 재지 않는다.
- `deferred`가 나오면 `scripts/verdict.py`가 `hypx` 묶음(800개)으로 한 번 더 재고, 그 결과만으로 이 함수를 다시 부른다. 그래도 `deferred`면 "차이를 확인하지 못했다"로 남긴다 (`EXP-03` 10.1). 함수는 몇 번째 측정인지 모른다.

## 10. 학습

```mermaid
sequenceDiagram
    participant T as scripts/train_ppo.py
    participant M as MaskablePPO
    participant VE as VecEnv (환경 4개)
    participant CB as CurriculumCallback
    participant L as train.csv
    participant CK as 체크포인트

    T->>VE: 환경 만들기, sampler = StageSampler(1)
    T->>M: 모델 만들기 (SmallCNN)
    T->>CK: 0% 저장
    loop total_steps까지
        M->>VE: n_steps만큼 굴리기 (마스크 적용)
        VE-->>M: 관측, 보상, 종료, info
        M->>CB: 끝난 판의 info 전달
        CB->>CB: info["stage"]가 현재 단계인 판만<br/>최근 100판 귀환 성공률, 유효 탐사율 갱신
        alt 창이 찼고, 승급 조건을 채웠고, stages의 마지막 단계가 아님
            CB->>VE: env_method("set_stage", 다음 단계, MIX_PREV)
            CB->>CB: 창 비우기
        end
        CB->>L: 한 줄 쓰기
        M->>M: PPO 갱신 (n_epochs)
        opt 25, 50, 100%에 닿음
            M->>CK: 저장
        end
    end
```

## 11. 커리큘럼

```mermaid
stateDiagram-v2
    [*] --> Stage1
    Stage1 --> Stage2 : 승급
    Stage2 --> Stage3 : 승급
    Stage3 --> Stage4 : 승급
    Stage4 --> [*] : total_steps 도달

    note right of Stage1
        open16, 배터리 수준 1.5
    end note
    note right of Stage2
        rooms16, 수준 0.5~1.5
        1단계 20% 섞기
    end note
    note right of Stage3
        rooms32, 수준 1.0~1.5
        2단계 20% 섞기
    end note
    note right of Stage4
        rooms32_tight, 수준 0.25~1.0
        3단계 20% 섞기
    end note
```

- **승급 조건**: 현재 단계의 최근 `PROMOTE_WINDOW`판(`info["stage"]`가 현재 단계인 판, 창이 다 찼을 때만)에서 귀환 성공률 ≥ `PROMOTE_RETURN_RATE`이고 유효 탐사율 평균 ≥ `PROMOTE_COVERAGE[단계]`.
- 유효 탐사율 조건이 없으면, 나가지 않고 바로 착륙하는 정책이 귀환 성공률 100%로 승급한다.
- 승급하면 최근 판 기록을 비운다. 단계는 내려가지 않는다.
- 4단계에서는 승급이 없다. `train(stages=...)`의 마지막 단계(예: 학습 시험의 2단계)에서도 승급하지 않는다. `total_steps`에 닿으면 끝난다.
- `total_steps`에 닿기 전에 어느 단계에서도 승급하지 못하면 그 사실을 학습 기록에 남기고 보고한다.

## 12. 장면 만들기

```mermaid
sequenceDiagram
    participant S as scripts/scene5_side_by_side.py
    participant V as evaluate
    participant R as rollout
    participant E as DroneExploreEnv
    participant RC as record
    participant RD as render

    S->>V: load_records(정책 기록), load_records(규칙 기록)
    S->>S: 규칙으로 건물 고르기 (차이가 중앙값에 가장 가까운 seed, 같으면 작은 seed)
    S->>V: parse_building_spec("stage4:<고른 seed>")
    V-->>S: Building
    loop 정책, 규칙
        S->>R: replay(env, building, rec.battery0, rec.actions, expect=rec)
        R->>E: reset, step 반복
        R-->>S: EpisodeTrace (기록과 다르면 ValueError)
    end
    S->>RC: side_by_side(traces, labels)
    loop 걸음마다
        RC->>RC: known_at(trace, t)
        RC->>RD: draw_top(building, known, cells[:t+1], battery, battery0)
        RD-->>RC: 그림
    end
    RC-->>S: 프레임
    S->>RC: write_gif(frames, 장면 폴더 scene5_side_by_side)
```

- 장면 스크립트는 건물을 고르는 규칙과, 그 규칙에 맞는 건물이 몇 개 중 몇 개인지를 장면 폴더의 `selection.json`에 남긴다.
- `replay(..., expect=rec)`는 다시 굴린 판의 성공 여부, 걸음 수, 탐사율이 기록과 다르면 `ValueError`를 낸다. 환경이나 생성기가 바뀌었다는 뜻이다. 장면 스크립트는 멈추고 조율 세션에 알린다.

## 13. 병합 요청

```mermaid
sequenceDiagram
    participant D as 개발 세션 (클라우드)
    participant O as 조율 세션 (클라우드)
    participant U as 사용자

    D->>D: uv run pytest -q 전부 통과
    D->>D: 자기 브랜치에 커밋, git push origin 브랜치
    D->>O: 병합 요청 메시지 (브랜치, 커밋, 한 일, 시험 수)
    O->>O: git fetch origin 브랜치<br/>git diff --stat develop...origin/브랜치<br/>소유 파일만 바뀌었는가
    alt 소유 밖 파일이 바뀜
        O-->>D: 돌려보냄 (무엇을 되돌릴지)
    else 사용자가 직접 보는 결과물
        O->>U: 확인 요청
        U-->>O: 승인 또는 고칠 점
    end
    O->>O: git merge --no-ff 브랜치
    O->>O: develop에서 uv run pytest -q
    alt 시험이 깨짐
        O->>O: 병합 되돌리기
        O-->>D: 돌려보냄 (깨진 시험)
    else 통과
        O->>O: git push origin develop
        O-->>D: develop 갱신 알림 (세 세션 모두)
        D->>D: git fetch origin develop, git merge origin/develop
    end
```

## 14. 측정에서 영상까지

```mermaid
flowchart TD
    S0["0단계: 공통 약속 코드<br/>contract.py, rollout.py, 의존성"] --> S1A["dev1: 센서, 귀환 거리, 환경"]
    S0 --> S1B["dev2: 규칙 기반 탐사, 평가 도구"]
    S0 --> S1C["dev3: 그림, 프레임, GIF"]
    S1A --> S1D["dev1: 문 위치, 건물 생성기"]
    S1D --> G1{"관문 1 (EXP-01)<br/>환경 속도, 높이의 뜻"}
    S1B --> G2
    G1 -->|"통과: 높이, 생성기 인자 확정"| G2{"관문 2 (EXP-02)<br/>넘을 여지"}
    G1 -->|"못 넘음"| F1["속도를 고치거나 3D 정의를 고침<br/>(사용자 결정)"]
    F1 --> G1
    G2 -->|"통과: C_BATTERY, 빠듯한 조건,<br/>넘어야 할 선, 승급 기준 확정"| FX["EXP-03 판정 기준 고정 (커밋)"]
    G2 -->|"못 넘음"| F2["센서 반경을 줄여 다시 재거나<br/>환경이나 주장을 고침 (사용자 결정)"]
    F2 --> G2
    FX --> G3{"관문 3: 16칸 학습 시험<br/>검증 귀환 성공률 80%"}
    G3 -->|"못 넘음"| F3["보상 조정. 그래도 안 되면<br/>귀환 방식 재결정 (사용자 결정)"]
    F3 --> G3
    G3 -->|"통과"| G4{"관문 4: 32칸 본 학습<br/>검증 귀환 성공률 80%"}
    G4 -->|"통과"| J["가설 판정 (EXP-03)"]
    G4 -->|"못 넘음"| J16["16칸에서 가설 판정<br/>32칸은 한계로 보고"]
    S1C --> SC["dev3: 장면, 그래프"]
    J --> SC
    J16 --> SC
    SC --> G5{"관문 5: 실험 동결"}
    G5 --> VID["대본, 녹화, 제출"]
```
