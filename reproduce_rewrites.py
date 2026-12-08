"""Reproduce the experiments on LLM-generated rewrites (Figs. 8-10) from the released texts in data/.

  python reproduce_rewrites.py segments | temperature | models | all  [--tokenizer NAME=PATH ...]

Each text has 700 tokens: an essay written under key A in which, after every run of about S tokens of key A, the next S
tokens are rewritten under key B, C or D in turn, where S is the segment length (keys A, B, C and D are keys 1, 2, 3 and 4
of the paper). The votes are rebuilt from the token ids with the tokenizer of the generator (downloaded from the Hugging
Face Hub, or a local copy given by --tokenizer, e.g. qwen0.5b=/path/to/Qwen2.5-0.5B-Instruct). The Oracle takes the signal
states from the generation record. The script prints the message accuracy of every decoder per condition, in percent, and
writes it to results/rewrites_<experiment>.csv.
"""
import argparse, csv, gzip, json, time
from pathlib import Path
import numpy as np
from chainvem import decoders as dec
from chainvem import watermark as wm

HERE = Path(__file__).resolve().parent
METHODS = ('Oracle', 'Chain-VEM', 'Chain-EM', 'Interval-Vote', 'VEM', 'EM', 'Full-Vote')
MODELS = {'qwen0.5b': 'Qwen2.5-0.5B-Instruct', 'qwen1.5b': 'Qwen2.5-1.5B-Instruct', 'llama1b': 'Llama-3.2-1B', 'opt1.3b': 'OPT-1.3B'}


def load(name):
    with gzip.open(HERE / 'data' / f'{name}.json.gz', 'rt') as f:
        return json.load(f)


class Votes:
    """Votes and true signal states of the released texts; one vocabulary permutation per generator and key."""
    def __init__(self, keys, tokenizers):
        self.keys, self.tokenizers, self.perms = keys, tokenizers, {}

    def __call__(self, docs):
        names = sorted(self.keys); Y = np.zeros((len(docs), len(names), len(docs[0]['ids']), wm.L)); signal = np.zeros(Y.shape[:3], bool)
        for j, d in enumerate(docs):
            if d['model'] not in self.perms:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(self.tokenizers.get(d['model'], d['hf_model']))
                self.perms[d['model']] = wm.permutations(len(tok), [self.keys[w] for w in names])
            for k, w in enumerate(names):
                Y[j, k] = wm.votes(d['ids'], self.perms[d['model']][self.keys[w]], self.keys[w])
                signal[j, k] = wm.signal_states(d['provenance'], w, np.abs(Y[j, k]).max(-1) > 0)
        truth = np.array([[d['messages'][w] for w in names] for d in docs])
        return Y, signal, truth


def decode(Y, signal):
    pred = {'Oracle': dec.oracle(Y, signal)}
    pred.update({name: f(Y) for name, f in dec.DECODERS.items()})
    return pred


def conditions(name):
    """(condition label, docs) for each point of an experiment; the label is the value on the axis of the figure."""
    seg = load('rewrites_segments')
    if name == 'segments':
        return seg['keys'], [(f'S={S}', [d for d in seg['docs'] if d['segment_length'] == S]) for S in range(4, 11)]
    six = [d for d in seg['docs'] if d['segment_length'] == 6]           # S = 6, Qwen2.5-0.5B-Instruct, temperature 1.0
    if name == 'temperature':
        other = load('rewrites_temperature')['docs']
        return seg['keys'], [(f'temperature={t}', six if t == 1.0 else [d for d in other if d['temperature'] == t]) for t in (0.9, 1.0, 1.1, 1.2, 1.3)]
    if name == 'models':
        other = load('rewrites_models')['docs']
        return seg['keys'], [(MODELS[m], six if m == 'qwen0.5b' else [d for d in other if d['model'] == m]) for m in MODELS]
    raise ValueError(name)


def run(name, tokenizers):
    t0 = time.time(); keys, conds = conditions(name); votes = Votes(keys, tokenizers); rows = []
    for label, docs in conds:
        Y, signal, truth = votes(docs); pred = decode(Y, signal)
        rows += [(label, len(docs), m, 100 * (pred[m] == truth).all(-1).mean()) for m in METHODS]
    (HERE / 'results').mkdir(exist_ok=True)
    with (HERE / 'results' / f'rewrites_{name}.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(('condition', 'texts', 'method', 'message_accuracy_percent'))
        w.writerows((c, n, m, round(a, 2)) for c, n, m, a in rows)
    print(f'{name} ({time.time() - t0:.0f} s), message accuracy (%):')
    for c in dict.fromkeys(r[0] for r in rows):
        print(f'  {c:22s}', '  '.join(f'{m} {a:6.2f}' for cc, _, m, a in rows if cc == c))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('experiment', nargs='?', default='all', choices=('segments', 'temperature', 'models', 'all'))
    ap.add_argument('--tokenizer', action='append', default=[], help='NAME=PATH, NAME in qwen0.5b, qwen1.5b, llama1b, opt1.3b')
    a = ap.parse_args(); tokenizers = dict(s.split('=', 1) for s in a.tokenizer)
    for name in (('segments', 'temperature', 'models') if a.experiment == 'all' else (a.experiment,)):
        run(name, tokenizers)
