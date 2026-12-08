"""Reproduce the synthetic experiments of the paper (Figs. 3-7).

  python reproduce_synthetic.py iterations | persistence | length | bits | keys | all

Each condition has 400 texts. The base scenario has K = 3 keys with 256 tokens each, 10% unwatermarked tokens (n = 853),
L = 32, vote bias eta = 0.093 and segment persistence rho = 0.9; each experiment changes one quantity. The script prints the
message accuracy (the fraction of keys whose message is recovered exactly) of every decoder, in percent, and writes it
with the bit error rate to results/<experiment>.csv.
"""
import csv, sys, time
from pathlib import Path
import numpy as np
from chainvem import decoders as dec
from chainvem.synthetic import SEED, fixture, ordered, counts_for, scenario

D = 400                                         # texts per condition
METHODS = ('Oracle', 'Chain-VEM', 'Chain-EM', 'Interval-Vote', 'VEM', 'EM', 'Full-Vote')
OUT = Path(__file__).resolve().parent / 'results'


def decode(Y, z, chunk=100):
    """All decoders on texts with votes Y and signal states z (the Oracle uses z); returns method -> (D, K, L) messages."""
    parts = {m: [] for m in METHODS}
    for lo in range(0, len(Y), chunk):
        y = Y[lo:lo + chunk]
        parts['Oracle'].append(dec.oracle(y, dec.signal_mask(z[lo:lo + chunk], y.shape[1])))
        for name, f in dec.DECODERS.items():
            parts[name].append(f(y))
    return {m: np.concatenate(v) for m, v in parts.items()}


def scores(pred, truth):
    """Message accuracy and bit error rate, in percent, of every decoder."""
    return {m: (100 * (p == truth).all(-1).mean(), 100 * (p != truth).mean()) for m, p in pred.items()}


def persistence_texts(rho):
    counts = counts_for(3, 256)
    return ordered(fixture(SEED, counts, D), rho, counts)


def conditions(name):
    """(condition label, texts) for each point of an experiment; the label is the value on the axis of the figure."""
    if name == 'persistence':
        return [(f'rho={rho}', lambda rho=rho: persistence_texts(rho)) for rho in (0.25, 0.5, 0.75, 0.9, 0.95)]
    if name == 'length':
        return [(f'n={counts_for(3, n_k).sum()}', lambda n_k=n_k: scenario(3, n_k, 0.9, D, SEED if n_k == 256 else SEED + n_k))
                for n_k in (128, 181, 256, 362, 512)]
    if name == 'bits':
        return [(f'L={L}', lambda L=L: scenario(3, 181, 0.9, D, SEED + 181, L=L)) for L in (1, 2, 4, 8, 16, 32)]
    if name == 'keys':
        return [(f'K={K}', lambda K=K: scenario(K, 256, 0.9, D, SEED if K == 3 else SEED + 1000 * K)) for K in (1, 2, 3, 4, 5, 6, 7, 8)]
    raise ValueError(name)


def iterations():
    """Fig. 3 (rho = 0.75): every decoder after 0, 1, ..., 20 iterations, or rounds for Interval-Vote; 0 is the Full-Vote
    start. The other experiments use the last point, i.e., 20 iterations or rounds."""
    Y, z, truth = persistence_texts(0.75); I = dec.ITERATIONS; rows = []
    traces = {m: [] for m in METHODS}
    for lo in range(0, D, 100):
        y = Y[lo:lo + 100]; fv = dec.full_vote(y)
        orc = dec.oracle(y, dec.signal_mask(z[lo:lo + 100], y.shape[1]))
        traces['Oracle'].append([orc] * (I + 1)); traces['Full-Vote'].append([fv] * (I + 1))
        traces['Interval-Vote'].append(dec.interval_vote(y, rounds=I, trace=True))
        for name in ('EM', 'VEM', 'Chain-EM', 'Chain-VEM'):
            traces[name].append(dec.DECODERS[name](y, trace=True))
    for i in range(I + 1):
        pred = {m: np.concatenate([t[i] for t in traces[m]]) for m in METHODS}
        rows += [(f'iterations={i}', m, a, e) for m, (a, e) in scores(pred, truth).items()]
    return rows


def run(name):
    t0 = time.time()
    if name == 'iterations':
        rows = iterations()
    else:
        rows = []
        for label, texts in conditions(name):
            Y, z, truth = texts()
            rows += [(label, m, a, e) for m, (a, e) in scores(decode(Y, z), truth).items()]
    OUT.mkdir(exist_ok=True)
    with (OUT / f'{name}.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(('condition', 'method', 'message_accuracy_percent', 'bit_error_rate_percent'))
        w.writerows((c, m, round(a, 2), round(e, 4)) for c, m, a, e in rows)
    print(f'{name} ({time.time() - t0:.0f} s), message accuracy (%):')
    for c in dict.fromkeys(r[0] for r in rows):
        print(f'  {c:14s}', '  '.join(f'{m} {a:6.2f}' for cc, m, a, _ in rows if cc == c))


if __name__ == '__main__':
    names = ('iterations', 'persistence', 'length', 'bits', 'keys')
    arg = sys.argv[1] if len(sys.argv) > 1 else 'all'
    for name in (names if arg == 'all' else (arg,)):
        run(name)
