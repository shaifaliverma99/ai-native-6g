"""Starvation-flag task (new exploratory task; not in the paper).
Label for epoch t: 1 if some slice that has users in epoch t holds < 1/12 of the epoch's demand, i.e. the ORIGINAL rule would give it weight 0.
Features: demand shares of epochs t-1..t-3 (+ flag of t-1). Train seeds 200-239 x3 episodes; test = evaluation seeds 0-4 x 10 episodes.
Metric: balanced accuracy (mean of recall on flag=0 and flag=1) with 95% bootstrap CI over test episodes. Baselines: majority, repeat previous flag."""
import sys, pathlib, os, warnings, csv, numpy as np
warnings.filterwarnings('ignore')
OUT = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path('/workspace/shaifali/ai6g_work/ai-native-6g-main'); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'experiments')); os.chdir(ROOT)
import run_mux as M
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score as bacc
def episodes(kappa, phi, seeds, n):
    S, F = [], []
    for s in seeds:
        env = M.env_fn(M.KAPPAS[kappa], 1.0, phi)(); env.rng = np.random.default_rng(s)
        for _ in range(n):
            env.reset(); sh, fl = [], []
            for k in env._ep:
                dem = np.array([(env.d[k] * (env.sl[k] == g)).sum() for g in range(3)]); cnt = np.array([(env.sl[k] == g).sum() for g in range(3)])
                share = dem / dem.sum(); sh.append(share); fl.append(int(((cnt > 0) & (share < 1/12)).any()))
            S.append(sh); F.append(fl)
    return np.array(S), np.array(F)
def table(S, F):
    X, y, ep = [], [], []
    for i in range(len(S)):
        for t in range(3, S.shape[1]):
            X.append(np.concatenate([S[i, t-1], S[i, t-2], S[i, t-3], [F[i, t-1]]])); y.append(F[i, t]); ep.append(i)
    return np.array(X), np.array(y), np.array(ep)
rng = np.random.default_rng(0); rows = []
for kappa in ['0.3', '1', '3', '10']:
    for phi in [0.0, 0.5, 0.9]:
        Xtr, ytr, _ = table(*episodes(kappa, phi, range(200, 240), 3)); Xte, yte, ep = table(*episodes(kappa, phi, M.EVAL_SEEDS, M.EVAL_EPISODES))
        preds = {'majority': np.full(len(yte), np.bincount(ytr, minlength=2).argmax()), 'previous flag': Xte[:, 9].astype(int)}
        for nm, m in [('logreg (balanced)', LogisticRegression(max_iter=3000, class_weight='balanced')), ('boosting (balanced)', HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, class_weight='balanced', random_state=0))]:
            preds[nm] = m.fit(Xtr, ytr).predict(Xte)
        ids = np.unique(ep); prev = round(float(yte.mean()), 3)
        for nm, p in preds.items():
            b = bacc(yte, p); bs = []
            for _ in range(1000):
                s = rng.choice(ids, len(ids)); ix = np.concatenate([np.flatnonzero(ep == e) for e in s]); bs.append(bacc(yte[ix], p[ix]))
            lo, hi = np.percentile(bs, [2.5, 97.5]); rows.append([kappa, phi, nm, round(b, 4), round(lo, 4), round(hi, 4), prev, int(yte.sum()), len(yte)])
            print(kappa, phi, f'{nm:20s} {b:.3f} [{lo:.3f},{hi:.3f}] prevalence {prev} ({int(yte.sum())}/{len(yte)})', flush=True)
csv.writer(open(OUT/'starve_flag_results.csv', 'w')).writerows([['kappa','phi','model','bal_acc','ci_lo','ci_hi','prevalence','n_pos','n_test']] + rows)
