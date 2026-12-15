"""Selection-aware cross-fitted fine-tuning of NEO-140 (phase-curve physics model).

Test NEOs are, by construction, NEOs without a NEOWISE diameter, and they differ from the
NEOWISE training NEOs in albedo (selection).  This script continues fine-tuning each published
reference model (runs5/phys_full_s{seed}.pt) on the NEOWISE training NEOs plus the non-NEOWISE
NEOs of K-1 of K folds of the test set, and predicts the remaining fold.  Every test prediction
therefore comes from a model that never saw that object's label.  Early stopping uses the NEOWISE
validation NEOs plus 15% of the in-fold non-NEOWISE NEOs.  The three test objects that also have a
NEOWISE diameter are never used for training.

Configurations
  control   : the same continued fine-tuning on NEOWISE NEOs only (no folds; tests extra training)
  mix       : NEOWISE + other test folds
  mix_flag  : as mix, plus an orbit-prior input equal to 1 for NEOs with a NEOWISE diameter and 0
              otherwise (the flag is known at prediction time for any NEO)
Usage: python crossfit_finetune.py --scratch DIR --config mix_flag --seed 0 --out runs8/cf_mix_flag_s0
"""
import argparse, copy, math, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import NEO140
from train import CONFIGS, run_epochs, batch

K_FOLDS = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scratch', required=True); ap.add_argument('--config', required=True, choices=['control', 'mix', 'mix_flag'])
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=80); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args(); S = a.scratch
    torch.set_num_threads(a.threads)
    D = torch.load(f'{S}/out/dataset_phys.pt', weights_only=False)
    split = np.array(D['split']); names = np.array(D['name'])
    tr = np.flatnonzero(split == 'neo_train'); va = np.flatnonzero(split == 'neo_val'); te = np.flatnonzero(split == 'neo_test')
    fl = pd.read_csv(f'{S}/out/test_flags_phys.csv').set_index('name').reindex(pd.Index(names[te]))
    excl = fl['exclude'].fillna(False).to_numpy(bool)
    flag = a.config == 'mix_flag'
    if flag:
        nw = torch.from_numpy(np.isin(split, ['neo_train', 'neo_val', 'pretrain']).astype(np.float32))[:, None]
        D = dict(D); D['orb'] = torch.cat([D['orb'], nw], 1)
    cfg = CONFIGS['fuse_hz']
    base_state = torch.load(f'{S}/runs5/phys_full_s{a.seed}.pt', weights_only=True)
    if flag:   # one extra orbit input, initialised to zero weight so training starts at the reference model
        w = base_state['orb.0.weight']; base_state = dict(base_state)
        base_state['orb.0.weight'] = torch.cat([w, torch.zeros(w.shape[0], 1)], 1)
    folds = np.random.default_rng(123).permutation(len(te)) % K_FOLDS      # same folds for every seed/config
    logf = open(a.out + '.log', 'w')
    def log(m): print(m, flush=True); logf.write(m + '\n'); logf.flush()
    keys = ['p140', 'logD_mean', 'lw', 'muD', 'sD', 'nll']
    res = {k: [None] * len(te) for k in keys}
    plan = [(None, np.arange(len(te)))] if a.config == 'control' else [(k, np.flatnonzero(folds == k)) for k in range(K_FOLDS)]
    for k, pred_pos in plan:
        torch.manual_seed(1000 * a.seed + (k or 0)); rng = np.random.default_rng(1000 * a.seed + (k or 0))
        m = NEO140(D['orb'].shape[1], D['vocab_sizes'], K=cfg['K'], M=cfg['M'], use_colour=True, learn_hsys=True, fuse_hz=True)
        m.load_state_dict(base_state)
        if k is None:
            tr_i, va_i = tr, va
        else:
            pool = te[(folds != k) & ~excl]; pool = pool[rng.permutation(len(pool))]
            nv = int(0.15 * len(pool))
            tr_i = np.concatenate([tr, pool[nv:]]); va_i = np.concatenate([va, pool[:nv]])
        run_epochs(m, D, torch.tensor(tr_i), torch.tensor(va_i), a.epochs, a.lr, 128, 10, log, f'{a.config} s{a.seed} fold {k}')
        m.eval(); b = batch(D, torch.tensor(te[pred_pos]))
        p = m.predict(b); nll = m.nll(b).detach()
        for j, pos in enumerate(pred_pos):
            for kk, v in [('p140', p['p140']), ('logD_mean', p['logD_mean']), ('lw', p['lw']), ('muD', p['muD']), ('sD', p['sD']), ('nll', nll)]:
                res[kk][pos] = v[j].numpy()
    out = {'neo_test': dict(idx=te, **{k: np.stack(v) for k, v in res.items()})}
    np.save(a.out + '.npy', out, allow_pickle=True)
    log(f'test nll (all 885, Eq. 11) = {out["neo_test"]["nll"].mean():.4f}')


if __name__ == '__main__':
    main()
