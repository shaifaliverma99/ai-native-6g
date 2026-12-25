"""Next-epoch dominant-slice classification (new exploratory task; not in the paper).
Target: slice with the largest demand in epoch t. Features: demand shares of epochs t-1..t-3.
Train seeds 200-239 (separate from tuning 100-102 and evaluation 0-4); test = evaluation seeds 0-4 x 10 episodes.
Metric: balanced accuracy (mean per-class recall). Baselines: majority class, repeat previous dominant slice."""
import sys, pathlib, numpy as np, csv
ROOT = pathlib.Path('/workspace/shaifali/ai6g_work/ai-native-6g-main'); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'experiments'))
import os; os.chdir(ROOT)
import run_mux as M
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score as bacc
def episodes(kappa, phi, seeds, n):
    out = []
    for s in seeds:
        env = M.env_fn(M.KAPPAS[kappa], 1.0, phi)(); env.rng = np.random.default_rng(s)
        for _ in range(n):
            env.reset(); idx = env._ep
            dem = np.array([[env.d[k][env.sl[k] == g].sum() if False else (env.d[k] * (env.sl[k] == g)).sum() for g in range(3)] for k in idx])
            out.append(dem / dem.sum(1, keepdims=True))
    return np.array(out)                     # (episodes, T, 3)
def table(E):
    X, y, ep = [], [], []
    for i, e in enumerate(E):
        for t in range(3, len(e)):
            X.append(np.concatenate([e[t-1], e[t-2], e[t-3]])); y.append(int(e[t].argmax())); ep.append(i)
    return np.array(X), np.array(y), np.array(ep)
rows = []
rng = np.random.default_rng(0)
for kappa in ['1', '10']:
    for phi in [0.0, 0.5, 0.9]:
        Etr = episodes(kappa, phi, range(200, 240), 1); Ete = episodes(kappa, phi, M.EVAL_SEEDS, M.EVAL_EPISODES)
        Xtr, ytr, _ = table(Etr); Xte, yte, ep = table(Ete)
        preds = {'majority': np.full(len(yte), np.bincount(ytr).argmax()), 'previous dominant': Xte[:, :3].argmax(1)}
        for nm, m in [('logreg (balanced)', LogisticRegression(max_iter=2000, class_weight='balanced')),
                      ('boosting (balanced)', HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, class_weight='balanced', random_state=0))]:
            preds[nm] = m.fit(Xtr, ytr).predict(Xte)
        eps_ids = np.unique(ep)
        for nm, p in preds.items():
            b = bacc(yte, p); bs = []
            for _ in range(1000):
                s = rng.choice(eps_ids, len(eps_ids)); ix = np.concatenate([np.flatnonzero(ep == e) for e in s]); bs.append(bacc(yte[ix], p[ix]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append([kappa, phi, nm, round(b, 4), round(lo, 4), round(hi, 4), np.bincount(yte, minlength=3).tolist()])
            print(kappa, phi, f'{nm:22s} {b:.3f} [{lo:.3f},{hi:.3f}] test class counts', np.bincount(yte, minlength=3).tolist(), flush=True)
csv.writer(open('dom_slice_results.csv', 'w')).writerows([['kappa', 'phi', 'model', 'bal_acc', 'ci_lo', 'ci_hi', 'test_class_counts']] + rows)
