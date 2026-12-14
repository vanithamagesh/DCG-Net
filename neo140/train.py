"""Pretrain on non-NEO asteroids, fine-tune on NEOWISE NEOs, predict held-out NEOs.

Configurations (ablations)
  full        : orbit prior x set-transformer colour likelihood, K=3, M=2, learned H noise
  orbit_only  : orbit prior alone (no colours)          -> "what colour adds"
  single_gauss: K=1, M=1                                -> value of mixture outputs
  no_hnoise   : H systematic fixed near zero            -> value of modelling H error
  no_pretrain : full model trained on NEOs only         -> value of main-belt transfer
  fuse_hz_summary: fuse_hz with per-colour summaries in place of the set transformer
"""
import argparse, copy, json, math, time
import numpy as np, torch
from model import NEO140

CONFIGS = {
    'full':         dict(K=3, M=2, use_colour=True, learn_hsys=True, pretrain=True),
    'orbit_only':   dict(K=3, M=2, use_colour=False, learn_hsys=True, pretrain=True),
    'single_gauss': dict(K=1, M=1, use_colour=True, learn_hsys=True, pretrain=True),
    'no_hnoise':    dict(K=3, M=2, use_colour=True, learn_hsys=False, pretrain=True),
    'no_pretrain':  dict(K=3, M=2, use_colour=True, learn_hsys=True, pretrain=False),
    # ZTF physics: fuse a ZTF phase-curve H with the catalogue H (data from augment_physics.py)
    'fuse_hz':      dict(K=3, M=2, use_colour=True, learn_hsys=True, pretrain=True, fuse_hz=True),
    # set-transformer ablation: per-colour-index summaries, everything else as fuse_hz
    'fuse_hz_summary': dict(K=3, M=2, use_colour=True, learn_hsys=True, pretrain=True, fuse_hz=True,
                            colour_encoder='summary'),
}
KEYS = ['tok_num', 'tok_cat', 'mask', 'orb', 'H', 'Herr', 'logD', 's_logD', 'is_neo']


def batch(D, idx):
    return {k: D[k][idx] for k in KEYS + ['Hz', 'Hz_err', 'has_hz'] if k in D}


def run_epochs(model, D, tr, va, epochs, lr, bs, patience, log, tag):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, bad = math.inf, None, 0
    for ep in range(epochs):
        model.train(); t0 = time.time()
        perm = tr[torch.randperm(len(tr))]
        tot = 0.0
        for s in range(0, len(perm), bs):
            b = batch(D, perm[s:s + bs])
            loss = model.nll(b).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); tot += loss.item() * len(b['H'])
        sched.step()
        model.eval()
        with torch.no_grad():
            v = torch.cat([model.nll(batch(D, va[s:s + 4096])) for s in range(0, len(va), 4096)]).mean().item()
        log(f'[{tag}] epoch {ep+1}/{epochs} train_nll={tot/len(perm):.4f} val_nll={v:.4f} '
            f'hsys={model.log_hsys.exp().detach().numpy().round(3).tolist()} ({time.time()-t0:.0f}s)')
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--config', default='full', choices=list(CONFIGS))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True, help='output prefix')
    ap.add_argument('--pre-epochs', type=int, default=6)
    ap.add_argument('--ft-epochs', type=int, default=80)
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    cfg = CONFIGS[a.config]
    D = torch.load(a.data, weights_only=False)
    split = np.array(D['split'])
    ix = {s: torch.tensor(np.flatnonzero(split == s)) for s in ['pretrain', 'neo_train', 'neo_val', 'neo_test']}
    logf = open(a.out + '.log', 'w')
    def log(m):
        print(m, flush=True); logf.write(m + '\n'); logf.flush()
    log(f'config={a.config} seed={a.seed} {cfg}')

    model = NEO140(D['orb'].shape[1], D['vocab_sizes'], K=cfg['K'], M=cfg['M'],
                   use_colour=cfg['use_colour'], learn_hsys=cfg['learn_hsys'], fuse_hz=cfg.get('fuse_hz', False),
                   colour_encoder=cfg.get('colour_encoder', 'set'))
    if not cfg['learn_hsys']:
        with torch.no_grad():
            model.log_hsys.fill_(math.log(1e-3))
    if cfg['pretrain']:
        pt = ix['pretrain'][torch.randperm(len(ix['pretrain']))]
        nv = max(2000, len(pt) // 50)
        run_epochs(model, D, pt[nv:], pt[:nv], a.pre_epochs, 2e-3, 512, 3, log, 'pretrain')
    run_epochs(model, D, ix['neo_train'], ix['neo_val'], a.ft_epochs,
               5e-4 if cfg['pretrain'] else 2e-3, 128, 10, log, 'finetune')

    model.eval()
    res = {}
    for s in ['neo_val', 'neo_test']:
        b = batch(D, ix[s])
        p = model.predict(b)
        res[s] = dict(idx=ix[s].numpy(), p140=p['p140'].numpy(), logD_mean=p['logD_mean'].numpy(),
                      nll=model.nll(b).detach().numpy(), lw=p['lw'].numpy(), muD=p['muD'].numpy(), sD=p['sD'].numpy())
    np.save(a.out + '.npy', res, allow_pickle=True)
    torch.save(model.state_dict(), a.out + '.pt')
    log(f'test nll={res["neo_test"]["nll"].mean():.4f}  hsys={model.log_hsys.exp().detach().numpy().round(3).tolist()}')


if __name__ == '__main__':
    main()
