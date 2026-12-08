"""Decoders of the paper: Full-Vote, Oracle, Interval-Vote, EM, VEM, Chain-VEM and the Chain-EM ablation.

The votes Y have shape (D, K, n, L) with entries in {-1, 0, +1}: D texts, K keys, n tokens and L bits, so that Y[d, k, t, i]
is the vote y_{t,k,i} of token t on bit i of key k in text d. An entry 0 marks a token that casts no vote under a key (its
context window is incomplete, or its (context, token) pair has occurred before). Every decoder handles the D texts
independently and returns the decoded messages, shape (D, K, L), with entries in {0, 1}.
With trace=True, an iterative decoder returns instead the list of the messages after 0, 1, 2, ... iterations (rounds for
Interval-Vote), where 0 is the Full-Vote start (Fig. 3 of the paper).
"""
import numpy as np
from scipy.special import expit, logsumexp

# Settings of Section VII-A of the paper
ITERATIONS = 20                                              # EM, VEM, Chain-EM and Chain-VEM: number of iterations
IV_ROUNDS, IV_KAPPA, IV_LAMBDA = 20, 0.09, 0.5               # Interval-Vote: number of rounds, token cost kappa, interval cost lambda
ETA0, ETA_MIN, ETA_MAX = 0.08, 0.01, 0.3                     # initial vote bias and the bias interval of eq. (45)
EPS = 1e-3                                                   # pseudo-count epsilon of eq. (44)
Q_SCALE = 32.0                                               # initial q(m): q(m_{k,i} = 1) = 1/2 + tanh(sum_t y_{t,k,i} / 32) / 2
P_DIAG = 0.9                                                 # initial diagonal of P


def full_vote(Y):
    """Full-Vote, eq. (18): majority vote over all tokens."""
    return (Y.sum(2) > 0).astype(int)


def oracle(Y, signal):
    """Oracle, eq. (17): majority vote over the signal tokens of each key; signal is the boolean mask (D, K, n) of the
    signal tokens of each key, as returned by signal_mask."""
    return ((Y * signal[..., None]).sum(2) > 0).astype(int)


def signal_mask(z, K):
    """Boolean mask (D, K, n) from signal states z (D, n) with values 0..K."""
    return z[:, None, :] == np.arange(1, K + 1)[None, :, None]


# ------------------------------------------------------------------------------------------------------------ Interval-Vote
def select_intervals(s, kappa, lam):
    """Mask of the token set that solves eq. (25) by dynamic programming over the tokens: it maximizes the sum of the
    scores s minus kappa per token and lam per interval; s has shape (..., n)."""
    n = s.shape[-1]; gain = s - kappa
    fin = np.full(s.shape[:-1], -np.inf); fout = np.zeros(s.shape[:-1])
    bin_ = np.zeros(s.shape, bool); bout = np.zeros(s.shape, bool)
    for t in range(n):
        cont, start = fin, fout - lam
        bin_[..., t] = cont >= start; nin = np.maximum(cont, start) + gain[..., t]
        bout[..., t] = fin > fout; nout = np.maximum(fout, fin)
        fin, fout = nin, nout
    state = fin > fout; mask = np.zeros(s.shape, bool)
    for t in range(n - 1, -1, -1):
        mask[..., t] = state
        state = np.where(state, bin_[..., t], bout[..., t])
    return mask


def interval_vote(Y, kappa=IV_KAPPA, lam=IV_LAMBDA, rounds=IV_ROUNDS, trace=False):
    """Interval-Vote (Algorithm 2). In each round, every bit i of every key k scores each token by how well its votes on
    the other bits agree with the current message, eq. (24), selects its intervals by eq. (25), and takes the majority
    vote over them, or over all tokens if no token is selected. With L = 1, the score uses the bit itself."""
    D, K, n, L = Y.shape; out = []
    for k in range(K):
        Yk = Y[:, k].astype(float); m = (Yk.sum(1) > 0).astype(int); tr = [m]
        for _ in range(rounds):
            agree = Yk * (2 * m - 1)[:, None, :]; tot = agree.sum(-1)
            if L > 1:
                s = (tot[:, None, :] - np.moveaxis(agree, 2, 1)) / (L - 1)
                sel = select_intervals(s, kappa, lam); w = np.einsum('dln,dnl->dl', sel.astype(float), Yk); empty = ~sel.any(-1)
            else:
                sel = select_intervals(tot / L, kappa, lam); w = np.einsum('dn,dnl->dl', sel.astype(float), Yk); empty = np.repeat((~sel.any(-1))[:, None], L, 1)
            w = np.where(empty, Yk.sum(1), w); m = (w > 0).astype(int); tr.append(m)
        out.append(tr)
    if trace:
        return [np.stack([out[k][r] for k in range(K)], 1) for r in range(rounds + 1)]
    return np.stack([out[k][-1] for k in range(K)], 1)


# ---------------------------------------------------------------------------------------------------------------- EM and VEM
def mixture(Y, point_mass, iterations=ITERATIONS, trace=False):
    """EM (point_mass=True, Algorithm 1) or VEM (point_mass=False) for i.i.d. signal states with mixing proportions pi.
    VEM keeps a probability q(m_{k,i} = 1) for each bit, whereas EM restricts q(m) to point masses, i.e., hard bits.
    Each iteration computes the state posteriors g_{t,k} of eq. (20), the expected numbers of tokens n_hat_k and the
    weighted votes w_{k,i} of eq. (21), and then updates pi, the bits and the vote biases (eqs. (22) and (23) for EM)."""
    D, K, n, L = Y.shape; Y = Y.astype(float); valid = np.any(Y != 0, -1).astype(float)          # (D, K, n)
    q1 = 0.5 + 0.5 * np.tanh(Y.sum(2) / Q_SCALE); eta = np.full((D, K), ETA0)                    # q1[d, k, i] = q(m_{k,i} = 1)
    pi = np.tile(np.r_[0.05, np.full(K, 0.95 / K)], (D, 1))
    if point_mass:
        q1 = (q1 > 0.5).astype(float)
    messages = [(q1 > 0.5).astype(int)]
    for _ in range(iterations):
        omega = np.log((1 + 2 * eta) / (1 - 2 * eta))
        ll = 0.5 * L * valid * np.log1p(-4 * eta ** 2)[:, :, None] + 0.5 * omega[:, :, None] * np.einsum('dknl,dkl->dkn', Y, 2 * q1 - 1)
        a = np.concatenate([np.zeros((D, 1, n)), ll], 1) + np.log(pi)[:, :, None]
        post = np.exp(a - logsumexp(a, axis=1, keepdims=True)); g = post[:, 1:]
        tok = valid.max(1)                                                                       # tokens with any vote
        pi = np.clip((post * tok[:, None]).sum(-1) / tok.sum(-1)[:, None], 1e-6, 1); pi /= pi.sum(1, keepdims=True)
        w = np.einsum('dkn,dknl->dkl', g, Y); n_hat = np.maximum((g * valid).sum(-1), 1e-9)                 # tokens with a vote under key k
        new = (w > 0).astype(float) if point_mass else expit(np.clip(omega[:, :, None] * w, -50, 50))
        eta = np.clip((w * (2 * new - 1)).sum(-1) / (n_hat * L) / 2, ETA_MIN, ETA_MAX); q1 = new
        messages.append((q1 > 0.5).astype(int))
    return messages if trace else messages[-1]


def em(Y, **kw):
    return mixture(Y, True, **kw)


def vem(Y, **kw):
    return mixture(Y, False, **kw)


# ------------------------------------------------------------------------------------------------------- Chain-VEM, Chain-EM
def initial_chain(K, diag=P_DIAG):
    """Initial transition matrix P (state 0 = no signal) and the fixed initial distribution pi^(1)."""
    P = np.full((K + 1, K + 1), (1 - diag) / K); np.fill_diagonal(P, diag); P[0] = np.r_[0.9, np.full(K, 0.1 / K)]
    return P, np.r_[0.05, np.full(K, 0.95 / K)]


def forward_backward(lphi, P, pi1):
    """Scaled forward-backward recursion for q(z) of eq. (35); lphi (D, n, K + 1) holds log phi_t(k), P has shape
    (D, K + 1, K + 1) and pi1 (K + 1,).
    Returns the state marginals g_{t,k} of eq. (38), shape (D, n, K + 1), the expected transition counts n_hat_{jk}, i.e.,
    the pairwise marginals of eq. (39) summed over the tokens, shape (D, K + 1, K + 1), and the log normalizers (D,)."""
    D, n, J = lphi.shape
    shift = lphi.max(-1, keepdims=True); E = np.exp(lphi - shift)
    A = np.empty((D, n, J)); A[:, 0] = pi1[None] * E[:, 0]
    norm = A[:, 0].sum(-1, keepdims=True); A[:, 0] /= norm; logz = np.log(norm[:, 0])
    for t in range(1, n):
        cur = np.einsum('da,dab->db', A[:, t - 1], P) * E[:, t]
        norm = cur.sum(-1, keepdims=True); A[:, t] = cur / norm; logz += np.log(norm[:, 0])
    g = np.empty((D, n, J)); g[:, -1] = A[:, -1]; beta = np.ones((D, J)); counts = np.zeros((D, J, J))
    for t in range(n - 1, 0, -1):
        prev = A[:, t - 1]; b = E[:, t] * beta
        nb = np.einsum('dab,db->da', P, b); pair = (prev * nb).sum(-1)
        counts += prev[:, :, None] * P * b[:, None, :] / pair[:, None, None]
        beta = nb / nb.sum(-1, keepdims=True)
        post = prev * beta; g[:, t - 1] = post / post.sum(-1, keepdims=True)
    return g, counts, logz + shift.sum((1, 2))


def log_phi(Y, q1, eta, valid):
    """log phi_t(k) of eq. (36), shape (D, n, K + 1), at the bit probabilities q1 (D, K, L) and the vote biases eta (D, K);
    phi_t(0) = 1."""
    omega = np.log1p(2 * eta) - np.log1p(-2 * eta)
    sums = np.einsum('dkni,dki->dkn', Y, 2 * q1 - 1)
    ll = 0.5 * Y.shape[-1] * valid * np.log1p(-4 * eta ** 2)[:, :, None] + 0.5 * omega[:, :, None] * sums
    return np.concatenate([np.zeros((Y.shape[0], Y.shape[2], 1)), ll.transpose(0, 2, 1)], axis=-1)


def chain(Y, point_mass=False, iterations=ITERATIONS, trace=False):
    """Chain-VEM (Algorithm 3) or, with point_mass=True, the Chain-EM ablation, in which q(m) is restricted to point
    masses, i.e., hard bits. In each iteration, the E-step updates q(z) by the forward-backward algorithm, eq. (35), and
    then q(m) by eq. (37); the M-step updates P by eq. (44) and the vote biases by eq. (45)."""
    Y = np.asarray(Y, dtype=float); D, K, n, L = Y.shape
    valid = np.any(Y != 0, axis=-1)
    P0, pi1 = initial_chain(K); P = np.tile(P0, (D, 1, 1))
    q1 = (Y.sum(2) > 0).astype(float) if point_mass else 0.5 + 0.5 * np.tanh(Y.sum(2) / Q_SCALE)   # q1[d, k, i] = q(m_{k,i} = 1)
    eta = np.full((D, K), ETA0)
    messages = [(q1 > 0.5).astype(int)]
    for _ in range(iterations):
        g, counts, _ = forward_backward(log_phi(Y, q1, eta, valid), P, pi1)                      # q(z)
        w = np.einsum('dnk,dkni->dki', g[:, :, 1:], Y)                                           # weighted votes w_{k,i}
        n_hat = np.einsum('dnk,dkn->dk', g[:, :, 1:], valid)                                     # expected numbers of tokens n_hat_k
        if point_mass:
            q1 = (w > 0).astype(float); mu = np.abs(w).sum(-1)
        else:
            omega = np.log1p(2 * eta) - np.log1p(-2 * eta); q1 = expit(omega[:, :, None] * w)    # q(m)
            mu = np.sum((2 * q1 - 1) * w, -1)
        eta = np.clip(np.divide(mu, 2 * L * n_hat, out=eta.copy(), where=n_hat > 0), ETA_MIN, ETA_MAX)
        c = counts + EPS; P = c / c.sum(-1, keepdims=True)
        messages.append((q1 > 0.5).astype(int))
    return messages if trace else messages[-1]


def chain_vem(Y, **kw):
    return chain(Y, False, **kw)


def chain_em(Y, **kw):
    return chain(Y, True, **kw)


DECODERS = {'Full-Vote': full_vote, 'Interval-Vote': interval_vote, 'EM': em, 'VEM': vem, 'Chain-EM': chain_em, 'Chain-VEM': chain_vem}
