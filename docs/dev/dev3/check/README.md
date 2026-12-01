# dev3 확인용 그림

가짜 자료로 만든 확인용 그림이다. 장면이 아니다.

- 건물: `contract.fixture_building()` (8×8×4)
- 판: `drone_rl.fake_env.FakeEnv`(센서가 이웃 6칸만 본다)에서 `rollout.random_policy(1)`, 배터리 60 (`viewer_*`), 40 (`top_last`, `layers_last`)
- `viewer_0.png`: 3D 화면 0걸음. `viewer_end.png`: 마지막 걸음. `viewer_cut.png`: 보이는 층을 z ≤ 1로 자른 화면
- `top_last.png`, `layers_last.png`: 위에서 본 지도와 층별 그림의 마지막 프레임

3D 화면을 직접 열어 보려면 (저장소 뿌리에서):

```
uv run python -c "
from drone_rl import contract as c, viewer
from drone_rl.fake_env import FakeEnv
from drone_rl.rollout import random_policy, run_episode
tr = run_episode(FakeEnv(), random_policy(1), c.fixture_building(), 60)
print(viewer.write_html(tr, c.scene_dir('dev3_check') / 'viewer_fixture.html', title='fixture check'))
"
```

만들어진 HTML은 plotly.js를 품고 있어 인터넷 없이 브라우저로 열린다.
