# rl-drone-exploration

배터리가 한정된 드론이 사전 지도 없이 3D 건물 내부를 최대한 넓게 탐색하는 경로를 스스로 정하고, 소진 전에 출발점으로 돌아오도록 학습시키는 경로탐색 강화학습 프로젝트입니다.

![드론이 처음 보는 건물을 탐사하는 3D 화면](outputs/scenes/scene1_intro/viewer3d/viewer3d_preview.gif)

---

## 결과

- 세 가지 배터리 조건 중 **두 조건(L0.25, L0.375)에서 가설 지지**
- 학습된 정책의 유효 탐사율이 최강 규칙 기반 기준선(`gainlos`)보다 **3%p 이상** 높음
- 전 방법·전 조건에서 **귀환 성공률 100%**

![배터리가 부족한 세 조건의 판정 결과](outputs/scenes/graphs/g2_verdict_summary.png)

| 배터리 | `gainlos` | 정책 | 차이 | 판정 |
|---|---|---|---|---|
| L0.125 | 0.331 | 0.360 | +2.93%p | 차이를 확인하지 못함 |
| L0.25 | 0.650 | 0.695 | **+4.46%p** | **가설 지지** |
| L0.375 | 0.880 | 0.914 | **+3.40%p** | **가설 지지** |

![배터리 수준별 유효 탐사율과 귀환 성공률](outputs/scenes/graphs/g1_battery_curve.png)

---

## 비교 영상

![판정용 건물 3000084, L0.25에서 gainlos와 정책을 나란히 비교](outputs/scenes/scene5_side_by_side/seed3000084_side_by_side.gif)

- 왼쪽 `gainlos` 0.584 / 오른쪽 정책 0.622 (유효 탐사율)
- 금색: 정책이 고른 목표 / 보라색: `gainlos`라면 골랐을 목표
- [정책이 기준선에 못 미친 건물의 비교](outputs/scenes/scene6_turn_back/lost_side_by_side.gif)
- [발표 영상 (8분)](outputs/video/slides_v1.mp4)

---

## 작동 방식

1. 탐사 경계에서 **왕복 가능한 후보 16개**를 선별 → 후보가 없으면 귀환 (규칙이 보장)
2. 후보마다 **주변 지도 조각**(13×13×6)을 이득 예측기(CNN)에 넣어 "새로 관측될 셀 수"를 예측
3. **예측 이득 ÷ 거리**가 가장 큰 후보를 선택, 최단 경로로 이동
4. 새로운 셀이 관측되면 목표를 재선택

자세한 방법, 개발 과정, 한계는 [연구 보고서](docs/research/REPORT.md)에 있습니다.

---

## 재현 방법

```bash
uv sync
```

```bash
uv run pytest -q
```

- **판정 정책으로 L0.25 조건의 판정용 건물을 재실행:** CPU 4개 기준 약 7분

```bash
uv run python scripts/eval_policy.py --policy ppo:map_32:0 --family stage4 --seeds hyp --battery L0.25 --name repro_map32_hyp_L0250
```

- **저장된 기록으로 판정표를 다시 만들기:**

```bash
uv run python scripts/verdict.py --report
```

- **학습 명령과 커밋:** `outputs/logs/<run>/meta.json`
- **평가 조건:** `outputs/eval/<기록 이름>/meta.json`
- **이전 커밋 해시:** [`docs/dev/commit-map.txt`](docs/dev/commit-map.txt)에서 새 해시로 찾을 수 있습니다.

---

## 저장소 구조

| 디렉터리 | 내용 |
|---|---|
| `src/drone_rl/` | 환경, 건물 생성기, 센서, 규칙 기반 탐사, 정책, 이득 예측기, PPO 연동, 평가, 시각화 |
| `scripts/` | 학습, 평가, 실험별 스크립트, 장면과 그래프 생성 |
| `tests/` | 테스트 532개 |
| `outputs/` | 체크포인트, 모델, 평가 기록, 실험 요약, 영상·그래프 (모두 git 관리) |
| `docs/research/` | 연구 정의, 결정 기록 26개, 실험 설계·결과, [**연구 보고서**](docs/research/REPORT.md) |
| `docs/dev/` | 개발 규칙, 공통 규약, 인수인계 문서 |

---

## 라이선스

[MIT](LICENSE)
