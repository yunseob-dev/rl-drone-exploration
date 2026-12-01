# dev3 확인용 그림

확인용 그림은 `outputs/scenes/dev3_check/`에 있다 (결정 16에 따라 추적한다). 장면이 아니다.

- 다시 만들기 (커밋한 깨끗한 상태에서): `uv run python scripts/scene_check.py`. `meta.json`에 커밋과 dirty 여부가 남는다.
- 건물: `contract.fixture_building()` (8×8×4). 판: 진짜 `DroneExploreEnv`, 배터리 `L1.0`, `nearest`와 `random`(seed 1).
- `top.gif`, `top_last.png`, `layers_last.png`, `sbs.gif`, `sbs_last.png`: 위에서 본 지도, 층별 그림, 나란히.
- `viewer_fixture.html`: 3D 화면 (plotly.js를 품고 있어 인터넷 없이 열린다). `viewer_0.png`, `viewer_end.png`, `viewer_cut.png`는 그 화면의 0걸음, 마지막 걸음, z ≤ 1로 자른 모습 (Playwright로 찍음).
- `g1_fixture.png`, `g4_fixture.png`, `g5_fixture.png`: 건물 하나에서 굴린 판으로 그린 그래프 1·4·5. 측정이 아니다.
- `g2_fake.png`: 손으로 만든 판정 dict로 그린 그래프 2.
