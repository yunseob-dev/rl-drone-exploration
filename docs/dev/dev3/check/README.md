# dev3 확인용 그림

확인용 그림은 `outputs/scenes/dev3_check/`에 있다 (결정 16에 따라 추적한다). 장면이 아니다.

- 다시 만들기 (커밋한 깨끗한 상태에서): `uv run python scripts/scene_check.py`. `meta.json`에 커밋과 dirty 여부가 남는다.
- 건물: `contract.fixture_building()` (8×8×4). 판: 진짜 `DroneExploreEnv`, 배터리 `L1.0`, `nearest`와 `random`(seed 1).
- `top.gif`, `top_last.png`, `layers_last.png`, `sbs.gif`, `sbs_last.png`: 위에서 본 지도, 층별 그림, 나란히.
- `viewer_fixture.html`: 3D 화면 (plotly.js를 품고 있어 인터넷 없이 열린다). `viewer_0.png`, `viewer_end.png`, `viewer_cut.png`는 그 화면의 0걸음, 마지막 걸음, z ≤ 1로 자른 모습 (Playwright로 찍음).
- `g1_fixture.png`, `g4_fixture.png`, `g5_fixture.png`: 건물 하나에서 굴린 판으로 그린 그래프 1·4·5. 측정이 아니다.
- `g2_fake.png`: 손으로 만든 판정 dict로 그린 그래프 2.
- 진짜 32×32×6 건물 `stage4:100`(학습 seed 범위), `L0.5`, `nearest`: `top_stage4_100.gif`, `top_stage4_100_last.png`, `layers_stage4_100_last.png`, `viewer_stage4_100.html`. `viewer_s4_0.png`, `viewer_s4_end.png`, `viewer_s4_cut.png`(z ≤ 2)는 그 3D 화면을 Playwright로 찍은 것이다.
- 3D 화면을 직접 열기: `uv run python scripts/viewer.py --policy nearest --building stage4:100 --battery L0.5` → `http://127.0.0.1:8765/`. `--out 파일.html`이면 파일로 쓴다.
