import sys, glob, numpy as np
from dm_control import suite
rng = np.random.default_rng(0)
# one array per episode, so a "data" slice never crosses an episode boundary (where actions jump at a reset)
eps = [np.load(f)["action"][1:] for f in sorted(glob.glob(sys.argv[1] + "/*.npz"))[:20]]
env = suite.load("cheetah", "run", task_kwargs={"random": 0})
def trial(rooty, policy, steps=250):  # steps = agent steps, action_repeat 2
    env.reset(); p = env.physics
    with p.reset_context():
        p.named.data.qpos["rooty"] = rooty; p.named.data.qpos["rootz"] = 0.3 if abs(rooty) > 2 else 0.1
    zz, rew = [], []
    acts = eps[rng.integers(len(eps))]
    assert len(acts) >= steps, f"episode has {len(acts)} actions, need {steps}"
    s = rng.integers(len(acts) - steps + 1)
    for t in range(steps):
        a = acts[s + t] if policy == "data" else rng.uniform(-1, 1, 6)
        r = 0
        for _ in range(2): r += env.step(a).reward or 0
        zz.append(p.named.data.xmat["torso", "zz"]); rew.append(r)
    zz = np.array(zz); return zz[0], np.median(zz[-50:]), float(np.mean(rew[-50:]))
for name, ry in [("upright", 0.0), ("rear-vertical", -1.5), ("on-back", np.pi)]:
    for pol in ["data", "random"]:
        res = np.array([trial(ry, pol) for _ in range(10)])
        rec = (res[:, 1] > 0.5).mean()
        print(f"{name:14s} {pol:6s} zz0 {res[:,0].mean():+.2f}  tail zz {res[:,1].mean():+.2f}  upright-at-end {rec:.0%}  tail reward {res[:,2].mean():.2f}")
