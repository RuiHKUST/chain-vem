"""Generate four-key rewrites with a language model (the texts of Figs. 8-10; the released texts are in data/).

  python generate_rewrites.py --model qwen0.5b --temperature 1.0 --segments 4,5,6,7,8,9,10 --topics 0-39,52-91 --out my_texts.json.gz

For each topic, the model writes a 720-token essay under key A, and the text keeps its first 700 tokens. After every run of
about S tokens of key A (geometric lengths with mean S, at least 3), the next S tokens are replaced by a continuation under
key B, C or D in turn, generated in the current context, where S is the segment length (keys A, B, C and D are keys 1, 2, 3
and 4 of the paper). Every key embeds its own 32-bit message by eq. (2) with delta = 0.75, a context window of two tokens
and top-100 sampling. The instruct models receive a chat prompt, the base models the same request as plain text. Sampling
uses numpy generators seeded from --seed, the topic and the segment length; regenerated texts can still differ from the
released ones across hardware and library versions.
"""
import argparse, gzip, json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from chainvem import watermark as wm

MODELS = {'qwen0.5b': 'Qwen/Qwen2.5-0.5B-Instruct', 'qwen1.5b': 'Qwen/Qwen2.5-1.5B-Instruct', 'llama1b': 'meta-llama/Llama-3.2-1B',
          'opt1.3b': 'facebook/opt-1.3b'}
INSTRUCT = {'qwen0.5b', 'qwen1.5b'}
REQUEST = 'Write a detailed informative essay of at least 800 words about {}. Explain several concrete points in full paragraphs.'
N_TOKENS, RUN_MIN = 700, 3


def main(a):
    tok = AutoTokenizer.from_pretrained(a.path or MODELS[a.model])
    model = AutoModelForCausalLM.from_pretrained(a.path or MODELS[a.model], dtype=torch.float32).eval()
    perms = wm.permutations(len(tok), wm.KEYS.values()); special = tok.all_special_ids
    topics = json.loads((Path(__file__).resolve().parent / 'data' / 'topics.json').read_text())

    def step(logits, prefix, w, msg, prng):
        logits = logits[:len(tok)] / a.temperature; logits[special] = -torch.inf
        val, ids = torch.topk(logits, wm.TOP); lp = torch.log_softmax(val.double(), -1).numpy(); ids = ids.numpy()
        score = lp + wm.DELTA * (wm.bits_of(perms[wm.KEYS[w]], prefix, ids, wm.KEYS[w]) == np.array(msg)).sum(-1)
        pt = np.exp(score - score.max()); pt /= pt.sum()
        return int(ids[min(int(np.searchsorted(np.cumsum(pt), float(prng.random()))), len(pt) - 1)])

    def rewrite(prompt, essay, S, msgs, rng, prng):
        ids, prov, ib, turn = [], [], 0, int(rng.integers(3))
        with torch.inference_mode():
            cache = model(input_ids=torch.tensor([prompt]), use_cache=True).past_key_values
            while ib < N_TOKENS:
                r = max(RUN_MIN, int(rng.geometric(1 / S))); run = essay[ib:min(ib + r, N_TOKENS)]
                for j in range(ib, min(ib + r, N_TOKENS)): ids.append(essay[j]); prov.append(['A', j])
                ib += r
                if ib >= N_TOKENS: break
                out = model(input_ids=torch.tensor([run]), past_key_values=cache, use_cache=True); cache = out.past_key_values
                w = 'BCD'[turn]; turn = (turn + 1) % 3; prefix = prompt + ids
                for _ in range(S):
                    v = step(out.logits[0, -1].clone(), prefix, w, msgs[w], prng); ids.append(v); prov.append([w, -1]); prefix.append(v)
                    out = model(input_ids=torch.tensor([[v]]), past_key_values=cache, use_cache=True); cache = out.past_key_values
                ib += S
        return ids[:N_TOKENS], prov[:N_TOKENS]

    docs, seed = [], a.seed
    for u in a.topics:
        rng = np.random.default_rng(seed + 10 * u); msgs = {w: rng.integers(0, 2, wm.L).tolist() for w in 'ABCD'}
        request = REQUEST.format(topics[u])
        if a.model in INSTRUCT:
            prompt = list(tok.apply_chat_template([{'role': 'system', 'content': 'You are a helpful assistant.'},
                                                   {'role': 'user', 'content': request + ' Output only the essay.'}], tokenize=True, add_generation_prompt=True))
        else:
            prompt = tok(request + '\n\nEssay:\n', add_special_tokens=True)['input_ids']
        prng, prefix, essay = np.random.default_rng(seed + 1000 * u + 1), list(prompt), []
        with torch.inference_mode():
            out = model(input_ids=torch.tensor([prompt]), use_cache=True); cache = out.past_key_values
            for _ in range(N_TOKENS + 20):
                v = step(out.logits[0, -1].clone(), prefix, 'A', msgs['A'], prng); essay.append(v); prefix.append(v)
                out = model(input_ids=torch.tensor([[v]]), past_key_values=cache, use_cache=True); cache = out.past_key_values
        for S in a.segments:
            ids, prov = rewrite(prompt, essay, S, msgs, np.random.default_rng(seed + 100 * S + u), np.random.default_rng(seed + 7 + 100 * S + u))
            docs.append(dict(topic_index=u, topic=topics[u], segment_length=S, model=a.model, hf_model=MODELS[a.model], temperature=a.temperature,
                             messages=msgs, ids=ids, provenance=prov))
            print(f'topic {u}, S={S}: {len(ids)} tokens', flush=True)
    with gzip.open(a.out, 'wt') as f:
        json.dump(dict(n_tokens=N_TOKENS, seed=seed, keys=wm.KEYS, docs=docs), f, separators=(',', ':'))


def ranges(s):
    return [i for part in s.split(',') for i in (range(int(part.split('-')[0]), int(part.split('-')[1]) + 1) if '-' in part else [int(part)])]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='qwen0.5b', choices=MODELS); ap.add_argument('--path', help='local copy of the model')
    ap.add_argument('--temperature', type=float, default=1.0); ap.add_argument('--segments', default='6', type=lambda s: [int(v) for v in s.split(',')])
    ap.add_argument('--topics', default='0-39,52-91', type=ranges); ap.add_argument('--seed', type=int, default=2026112102)
    ap.add_argument('--out', required=True)
    torch.set_num_threads(1); main(ap.parse_args())
