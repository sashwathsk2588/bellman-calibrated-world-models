import sys, glob, numpy as np
fs = sorted(glob.glob(sys.argv[1] + "/*.npz"))
rets, lows, mins, tails = [], [], [], []
for f in fs:
    with np.load(f) as z:
        r = z["reward"][1:].astype(float); a = z["action"]
    rets.append(r.sum())
    w = np.convolve(r, np.ones(50) / 50, "valid")      # 50 agent-step (100 env-step) window
    mins.append(w.min()); tails.append(r[-100:].mean())
    lows.append((w < 0.1).mean())
rets = np.array(rets); mins = np.array(mins)
print("n", len(fs), "len", len(r), "act", a.shape, "per-step r range", r.min(), r.max())
print("return  mean %.1f  sd %.1f  min %.1f  max %.1f" % (rets.mean(), rets.std(), rets.min(), rets.max()))
print("return pct", np.percentile(rets, [0, 5, 25, 50, 75, 95, 100]).round(1))
print("min 50-step window mean reward pct", np.percentile(mins, [0, 5, 25, 50]).round(3))
print("episodes with any 50-step window < 0.1:", int((mins < 0.1).sum()), " < 0.3:", int((mins < 0.3).sum()))
print("tail-100 mean reward pct", np.percentile(tails, [0, 5, 50]).round(3))
for i in np.argsort(mins)[:6]:
    print("  lowest", fs[i].split("/")[-1][:40], "ret %.1f minwin %.3f tail %.3f lowfrac %.2f" % (rets[i], mins[i], tails[i], lows[i]))
