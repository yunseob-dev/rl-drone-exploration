# 손으로 찍은 확인용 그림

- `scene1_viewer_{0,end,cut}.png`: `outputs/scenes/scene1_intro/viewer.html`(당시 L0.5 판)을 Playwright로 연 0걸음, 마지막 걸음, z ≤ 2로 자른 모습. plotly.js를 assets에서 읽는지 확인한 것.
- `stage4_100_pathcut_z2.png`: `scripts/viewer.py --policy nearest --building stage4:100 --battery L0.5`의 3D 화면을 z ≤ 2로 자른 모습. 길도 함께 잘리는지 확인한 것.

장면이 아니다. 같은 그림은 `scripts/viewer.py`와 Playwright로 다시 만들 수 있다.
