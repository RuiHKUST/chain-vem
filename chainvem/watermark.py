"""Stateless Binomial watermark used for the LLM-generated rewrites (Section II-A and VII-D of the paper).

Each key has a permutation of the vocabulary. The context of token t is the sum of the permuted ids of the two previous
tokens, its context window; hashing (context, token) with the key gives L = 32 pseudorandom bits, and the vote of token t
on bit i is +1 if that bit is 1 and -1 otherwise, eq. (3). Generation samples from the top-100 next-token distribution
reweighted by exp(delta * number of bits that agree with the message), eq. (2), with watermark strength delta = 0.75.
In the scripts and the data, the keys are named A, B, C and D; they are keys 1, 2, 3 and 4 of the paper.

The functions _uniform and bernoulli_bits are the CPU pseudorandom generator of the Binomial watermark (T. Gloaguen,
R. Staab, M. Vero and M. Vechev), used under the MIT License:

    Copyright (c) 2026 Thibaud Gloaguen, Robin Staab, Mark Vero, Martin Vechev

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
    rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
    persons to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
    Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
    WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
    COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
import numpy as np
import torch

H, L, DELTA, TOP = 2, 32, 0.75, 100            # context window, message length L, watermark strength delta, top-k
KEYS = {'A': 20261019, 'B': 8675309, 'C': 31415926, 'D': 27182818}


def _uniform(offsets, seed):
    u = offsets.to(torch.int32) + seed
    u ^= (u >> 16); u *= -2048144789; u ^= (u >> 13); u *= -1028477387; u ^= (u >> 16)
    return (u & 0x7FFFFF).float() * (1.0 / 8388608.0)


def bernoulli_bits(offsets, seed, k, bits_per_uniform=23, stride=0x9E3779B9):
    """k pseudorandom bits per offset, int32 tensor of shape (*offsets.shape, k)."""
    shape = offsets.shape; flat = offsets.reshape(-1).to(torch.int64)
    n_chunks = (k + bits_per_uniform - 1) // bits_per_uniform
    chunk = flat[:, None] + torch.arange(n_chunks, dtype=torch.int64)[None, :] * int(stride)
    u = _uniform(chunk.reshape(-1), seed).reshape(flat.numel(), n_chunks)
    ints = torch.floor(u * float(1 << bits_per_uniform)).to(torch.int64)
    bits = ((ints[..., None] >> torch.arange(bits_per_uniform, dtype=torch.int64)) & 1).to(torch.int32)
    return bits.reshape(flat.numel(), n_chunks * bits_per_uniform)[:, :k].reshape(*shape, k)


def permutations(vocab_size, keys):
    return {k: torch.randperm(vocab_size, generator=torch.Generator().manual_seed(k)) for k in keys}


def bits_of(perm, prefix, ids, key):
    """Pseudorandom bits (len(ids), L) of the candidate tokens ids after the context window prefix[-H:]."""
    ctx = int(torch.sum(perm[torch.tensor(prefix[-H:])]).item()) % (2**32 - 1)
    v = torch.tensor(ids, dtype=torch.int64)
    o = torch.hash_tensor(torch.stack([torch.full_like(v, ctx), v], -1), dim=-1).to(torch.int64)
    return bernoulli_bits(o, key, L).numpy()


def votes(ids, perm, key):
    """Votes (n, L) in {-1, 0, +1} of a token sequence under one key, eq. (3); the first H tokens and repeated
    (context, token) pairs cast no vote."""
    n = len(ids); Y = np.zeros((n, L))
    ctx = ((perm[torch.tensor(ids[:-2])] + perm[torch.tensor(ids[1:-1])]) % (2**32 - 1)).to(torch.int64)
    v = torch.tensor(ids[2:], dtype=torch.int64)
    o = torch.hash_tensor(torch.stack([ctx, v], -1), dim=-1).to(torch.int64)
    bits = bernoulli_bits(o, key, L).numpy(); seen = set()
    for j in range(n - 2):
        pair = (int(ctx[j]), int(v[j]))
        if pair in seen: continue
        seen.add(pair); Y[j + 2] = 2 * bits[j] - 1
    return Y


def signal_states(prov, writer, valid):
    """True signal tokens of one key from the generation record: a token written by this key carries its signal if it
    was generated in its current context, i.e., it is a rewritten token or its two predecessors are still the original
    tokens before it (Section III-A, Fig. 2); prov[t] = (writer, index in the original essay or -1 for rewritten tokens)."""
    mask = np.zeros(len(prov), bool)
    for t in range(H, len(prov)):
        if prov[t][0] != writer: continue
        own = prov[t][1] < 0 or (prov[t - 1][0] == writer and prov[t - 2][0] == writer
                                 and prov[t - 1][1] == prov[t][1] - 1 and prov[t - 2][1] == prov[t][1] - 2)
        mask[t] = own and valid[t]
    return mask
