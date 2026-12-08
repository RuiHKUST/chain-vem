"""Synthetic texts of the mixed-key vote model, eq. (13) of the paper (Section VII-A).

A text has n_k tokens of each of K keys and a proportion pi0 of unwatermarked tokens. Every token of key k carries its
signal: each of its L votes under key k agrees with the message bit with probability 1/2 + eta, and all its other votes are
fair. The tokens of each source are cut into pieces: two neighboring tokens of a source stay in one piece with probability
rho, the segment persistence. The pieces of all sources are placed in a uniformly random order, and neighboring pieces of
one source form one segment. Changing rho only reorders the tokens: the sources, messages and votes of a text stay the
same (Fig. 4).
"""
import numpy as np

ETA = 0.093                     # vote bias of the synthetic texts
L_GEN = 32                      # bits generated per message; experiments with smaller L use the first L bits
SEED = 20261082702              # seed of the paper's synthetic texts


def fixture(seed, counts, D, eta=ETA, L=L_GEN):
    """Sources, messages, votes and the random draws that fix the token order, for D texts with counts[0]
    unwatermarked tokens and counts[k] tokens of key k. Votes are int8 (K, D, n, L)."""
    rng = np.random.default_rng(seed); K = len(counts) - 1; n = int(counts.sum())
    sources = np.repeat(np.arange(K + 1), counts)
    messages = rng.integers(0, 2, (K, D, L))
    votes = np.empty((K, D, n, L), np.int8)
    for k in range(K):
        prob = np.where(sources == k + 1, .5 + eta, .5)
        agree = rng.random((D, n, L)) < prob[None, :, None]
        votes[k] = np.where(agree, 2 * messages[k, :, None] - 1, -(2 * messages[k, :, None] - 1))
    token_lists = np.empty((D, n), np.int32); ends = np.r_[0, counts.cumsum()]
    for d in range(D):
        for lo, hi in zip(ends[:-1], ends[1:]):
            token_lists[d, lo:hi] = rng.permutation(np.arange(lo, hi))
    cuts = rng.random((D, n)); ranks = rng.random((D, n))
    return sources, messages, votes, token_lists, cuts, ranks


def permutation(rho, counts, token_lists, cuts, ranks):
    """Token order of each text: the tokens of each source are cut into pieces with segment persistence rho, and the
    pieces of all sources are placed in a random order."""
    D, n = token_lists.shape; perms = np.empty_like(token_lists); ends = np.r_[0, counts.cumsum()]
    for d in range(D):
        pieces, rank = [], []
        for lo, hi in zip(ends[:-1], ends[1:]):
            split = np.r_[lo, np.flatnonzero(cuts[d, lo + 1:hi] >= rho) + lo + 1, hi]
            for a, b in zip(split[:-1], split[1:]):
                pieces.append(token_lists[d, a:b]); rank.append(ranks[d, a])
        perms[d] = np.concatenate([pieces[j] for j in np.argsort(rank)])
    return perms


def ordered(fix, rho, counts, L=L_GEN):
    """Votes Y (D, K, n, L), signal states z (D, n) and messages (D, K, L) of the texts of fix in the order set by rho."""
    sources, messages, votes, tokens, cuts, ranks = fix
    perm = permutation(rho, counts, tokens, cuts, ranks)
    Y = np.stack([np.take_along_axis(votes[k], perm[..., None], axis=1)[..., :L] for k in range(votes.shape[0])], 1)
    return Y, sources[perm], messages[:, :, :L].transpose(1, 0, 2)


def counts_for(K, n_k, pi0=0.1):
    """Token counts: round(pi0 / (1 - pi0) * K * n_k) unwatermarked tokens, then n_k tokens per key."""
    return np.r_[int(round(pi0 / (1 - pi0) * K * n_k)), np.full(K, n_k)]


def scenario(K, n_k, rho, D, seed, pi0=0.1, L=L_GEN):
    """D texts with K keys, n_k tokens per key, a proportion pi0 of unwatermarked tokens and segment persistence rho."""
    counts = counts_for(K, n_k, pi0)
    return ordered(fixture(seed, counts, D), rho, counts, L=L)
