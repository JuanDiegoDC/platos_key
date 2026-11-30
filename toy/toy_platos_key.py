#!/usr/bin/env python3
"""
toy_platos_key.py

A toy version of "Plato's Key" (Cheng, Liu, Yau & Re, Hazy Research, 25 Nov 2026)
run in the setting of Saxe, McClelland & Ganguli (2014; PNAS 2019): small networks
trained on hierarchically structured "facts" about items.

Question: two networks are trained independently on the same facts. Does a
closed-form orthogonal Procrustes rotation plus one global scale let network B
use network A's hidden "key" for an item, i.e. make B output its own answer for
that item when fed A's key?

Theory hook: in deep linear networks trained from small initialisation, the hidden
weights converge to W1 = R sqrt(A) V^T, where R is an arbitrary orthogonal matrix
fixed by the random init. Two such networks should differ at the hidden layer by a
rotation, which is exactly the symmetry Procrustes removes. Nothing guarantees this
for nonlinear networks or for large (lazy-regime) initialisation.

Experiments
  E1  rotation transfer by architecture and init scale, with controls
  E2  compression: accuracy vs number of principal components kept
  E3  depth profile in 4-hidden-layer nets: mutual-kNN similarity vs functional transfer

Pure numpy. Runs on a laptop CPU in about five minutes (E3 is the slow part).

First run (5 seeds, held-out items, chance 0.8%):
  E1  rotation vs unconstrained linear map (ridge)
        linear, small init  100% / 100%     linear, 4x init (lazy)  39% / 100%
        tanh, small init    100% / 100%     relu, small init        22% /  38%
      random-rotation and shuffled-pair controls <= 1.5%
  E2  linear nets: 8 PCs 26%, 16 PCs 68% (87% of key variance), 32 PCs 100%
  E3  deep relu: mutual kNN 20->80% and transfer 9->69% both rise with depth,
      so the post's dissociation between the two is NOT reproduced here
"""
import numpy as np

DEPTH, N_OUT, DECAY = 7, 30, 0.7   # 2**7 = 128 items, 30 attribute dimensions
H_A, H_B = 48, 40                  # different widths, so the map is semi-orthogonal
SEEDS = range(5)
TRAIN_FRAC = 0.7                   # items used to fit the map; the rest are held out

ACTS = {
    "linear": (lambda z: z, lambda z: np.ones_like(z)),
    "tanh": (np.tanh, lambda z: 1.0 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(z, 0.0), lambda z: (z > 0).astype(float)),
}


# ----------------------------------------------------------------------------- data
def make_tree_data(seed):
    """Items are leaves of a binary tree; an item's attributes are the sum of random
    vectors attached to every node on its root-to-leaf path (variance decays with depth),
    so coarse facts (top of the tree) dominate and fine facts (siblings) are small."""
    rng = np.random.default_rng(1000 + seed)
    n = 2 ** DEPTH
    Y = np.zeros((n, N_OUT))
    for level in range(1, DEPTH + 1):
        nodes = rng.normal(0.0, DECAY ** level, size=(2 ** level, N_OUT))
        Y += nodes[np.arange(n) >> (DEPTH - level)]
    Y -= Y.mean(0)
    return np.eye(n), Y          # one-hot inputs: whitened, as in Saxe et al.


# ----------------------------------------------------------------------------- nets
class MLP:
    def __init__(self, sizes, act, init_scale, seed):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0.0, init_scale / np.sqrt(a), size=(b, a))
                  for a, b in zip(sizes[:-1], sizes[1:])]
        self.f, self.df = ACTS[act]

    def forward(self, X):
        zs, hs = [], [X]
        for l, W in enumerate(self.W):
            z = hs[-1] @ W.T
            zs.append(z)
            hs.append(self.f(z) if l < len(self.W) - 1 else z)   # linear read-out
        return zs, hs

    def run_from(self, h, layer):
        """Inject activations h at hidden layer `layer` (index into hs) and finish the pass."""
        for l in range(layer, len(self.W)):
            z = h @ self.W[l].T
            h = self.f(z) if l < len(self.W) - 1 else z
        return h

    def train(self, X, Y, lr, steps):
        for _ in range(steps):
            zs, hs = self.forward(X)
            delta = hs[-1] - Y                       # summed squared error
            for l in reversed(range(len(self.W))):
                g = delta.T @ hs[l]
                if l > 0:
                    delta = (delta @ self.W[l]) * self.df(zs[l - 1])
                self.W[l] -= lr * g
        _, hs = self.forward(X)
        return float(np.sum((hs[-1] - Y) ** 2) / np.sum(Y ** 2))   # relative error


# ----------------------------------------------------------------------------- maps
def _center(KA, KB):
    muA, muB = KA.mean(0), KB.mean(0)
    return muA, muB, KA - muA, KB - muB


def procrustes(KA, KB):
    """Plato's Key map: z_B = mu_B + s * R (z_A - mu_A), R from SVD, s = Frobenius ratio."""
    muA, muB, ZA, ZB = _center(KA, KB)
    U, _, Vt = np.linalg.svd(ZB.T @ ZA, full_matrices=False)
    R = U @ Vt
    s = np.linalg.norm(ZB) / np.linalg.norm(ZA)
    return lambda K: muB + s * (K - muA) @ R.T


def ridge(KA, KB, lam=1e-2):
    muA, muB, ZA, ZB = _center(KA, KB)
    W = np.linalg.solve(ZA.T @ ZA + lam * np.eye(ZA.shape[1]), ZA.T @ ZB)
    return lambda K: muB + (K - muA) @ W


def random_semi_orthogonal(rows, cols, rng):
    if rows <= cols:
        Q, _ = np.linalg.qr(rng.normal(size=(cols, rows)))
        return Q.T
    Q, _ = np.linalg.qr(rng.normal(size=(rows, cols)))
    return Q


def random_rotation(KA, KB, seed=0):
    muA, muB, ZA, ZB = _center(KA, KB)
    R = random_semi_orthogonal(ZB.shape[1], ZA.shape[1], np.random.default_rng(seed))
    s = np.linalg.norm(ZB) / np.linalg.norm(ZA)
    return lambda K: muB + s * (K - muA) @ R.T


def shuffled_procrustes(KA, KB, seed=0):
    perm = np.random.default_rng(seed).permutation(len(KB))
    return procrustes(KA, KB[perm])


def pca_procrustes(k):
    """Keep the top-k principal components of each model's keys; the recipient's other
    components are set to their training mean (as in the post's compression test)."""
    def mapper(KA, KB):
        muA, muB, ZA, ZB = _center(KA, KB)
        PA = np.linalg.svd(ZA, full_matrices=False)[2][:k]
        PB = np.linalg.svd(ZB, full_matrices=False)[2][:k]
        CA, CB = ZA @ PA.T, ZB @ PB.T
        U, _, Vt = np.linalg.svd(CB.T @ CA, full_matrices=False)
        R = U @ Vt
        s = np.linalg.norm(CB) / np.linalg.norm(CA)
        return lambda K: muB + (s * ((K - muA) @ PA.T) @ R.T) @ PB
    return mapper


# ----------------------------------------------------------------------------- metrics
def transfer_acc(A, B, la, lb, X, tr, te, mapper):
    """Share of held-out items for which B, fed A's mapped key, outputs B's own answer
    for that item (nearest neighbour among B's answers for all 128 items; chance = 0.8%)."""
    _, hA = A.forward(X)
    _, hB = B.forward(X)
    KA, KB = hA[la], hB[lb]
    m = mapper(KA[tr], KB[tr])
    Yhat = B.run_from(m(KA[te]), lb)
    Yref = hB[-1]
    d = ((Yhat[:, None, :] - Yref[None, :, :]) ** 2).sum(-1)
    return float((d.argmin(1) == te).mean())


def mutual_knn(KA, KB, k=10):
    """Mutual k-nearest-neighbour alignment (the metric of the PRH paper, Huh et al. 2024)."""
    def knn(K):
        d = ((K[:, None, :] - K[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d, np.inf)
        return np.argsort(d, axis=1)[:, :k]
    nA, nB = knn(KA), knn(KB)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(nA, nB)]))


def split(seed, n):
    perm = np.random.default_rng(2000 + seed).permutation(n)
    cut = int(TRAIN_FRAC * n)
    return perm[:cut], perm[cut:]


def fmt(xs):
    xs = np.asarray(xs) * 100
    return f"{xs.mean():5.1f}% ± {xs.std():4.1f}"


# ----------------------------------------------------------------------------- E1
def e1():
    print("\nE1  Rotation transfer at the hidden layer (1 hidden layer, widths 48 -> 40)")
    print("    held-out items, 5 seeds, chance = 0.8%\n")
    configs = [("linear", 0.01, 0.002, 12000), ("linear", 1.0, 0.002, 12000),
               ("linear", 4.0, 0.002, 12000), ("tanh", 0.01, 0.002, 12000),
               ("relu", 0.01, 0.002, 12000), ("relu", 1.0, 0.002, 12000)]
    maps = [("Procrustes + scale", procrustes), ("ridge", ridge),
            ("random rotation", random_rotation), ("shuffled pairs", shuffled_procrustes)]
    header = f"    {'net':7s} {'init':>5s} {'train err':>9s} | " + " | ".join(f"{m:>18s}" for m, _ in maps)
    print(header)
    print("    " + "-" * (len(header) - 4))
    for act, init, lr, steps in configs:
        res = {m: [] for m, _ in maps}
        errs = []
        for s in SEEDS:
            X, Y = make_tree_data(s)
            A = MLP([X.shape[1], H_A, N_OUT], act, init, seed=10 * s + 1)
            B = MLP([X.shape[1], H_B, N_OUT], act, init, seed=10 * s + 2)
            errs += [A.train(X, Y, lr, steps), B.train(X, Y, lr, steps)]
            tr, te = split(s, X.shape[0])
            for name, mp in maps:
                res[name].append(transfer_acc(A, B, 1, 1, X, tr, te, mp))
        print(f"    {act:7s} {init:5.2f} {np.mean(errs):9.4f} | "
              + " | ".join(f"{fmt(res[m]):>18s}" for m, _ in maps))


# ----------------------------------------------------------------------------- E2
def e2():
    print("\nE2  Compression: accuracy vs principal components kept per model")
    print("    (share of the recipient's key variance in those components in brackets)\n")
    ks = [1, 2, 4, 8, 16, 32, 40]
    for act in ["linear", "relu"]:
        acc = {k: [] for k in ks}
        var = {k: [] for k in ks}
        for s in SEEDS:
            X, Y = make_tree_data(s)
            A = MLP([X.shape[1], H_A, N_OUT], act, 0.01, seed=10 * s + 1)
            B = MLP([X.shape[1], H_B, N_OUT], act, 0.01, seed=10 * s + 2)
            A.train(X, Y, 0.002, 12000)
            B.train(X, Y, 0.002, 12000)
            tr, te = split(s, X.shape[0])
            _, hB = B.forward(X)
            sv = np.linalg.svd(hB[1][tr] - hB[1][tr].mean(0), compute_uv=False) ** 2
            for k in ks:
                acc[k].append(transfer_acc(A, B, 1, 1, X, tr, te, pca_procrustes(k)))
                var[k].append(sv[:k].sum() / sv.sum())
        row = "  ".join(f"k={k}: {100*np.mean(acc[k]):5.1f}% [{100*np.mean(var[k]):3.0f}%]" for k in ks)
        print(f"    {act:7s} {row}")


# ----------------------------------------------------------------------------- E3
def e3():
    print("\nE3  Depth profile, 4 hidden layers (widths 48 -> 40), same-layer swaps")
    print("    geometric similarity (mutual kNN, k=10) vs functional transfer (Procrustes)\n")
    for act, init, lr, steps in [("linear", 0.3, 0.0005, 30000), ("relu", 1.0, 0.0005, 30000)]:
        L = 4
        mk = np.zeros((len(SEEDS), L))
        tf = np.zeros((len(SEEDS), L, L))
        errs = []
        for i, s in enumerate(SEEDS):
            X, Y = make_tree_data(s)
            A = MLP([X.shape[1]] + [H_A] * L + [N_OUT], act, init, seed=10 * s + 1)
            B = MLP([X.shape[1]] + [H_B] * L + [N_OUT], act, init, seed=10 * s + 2)
            errs += [A.train(X, Y, lr, steps), B.train(X, Y, lr, steps)]
            tr, te = split(s, X.shape[0])
            _, hA = A.forward(X)
            _, hB = B.forward(X)
            for la in range(1, L + 1):
                mk[i, la - 1] = mutual_knn(hA[la], hB[la])
                for lb in range(1, L + 1):
                    tf[i, la - 1, lb - 1] = transfer_acc(A, B, la, lb, X, tr, te, procrustes)
        print(f"    {act} (init {init}, train err {np.mean(errs):.4f})")
        print("      layer      " + "  ".join(f"{l:>7d}" for l in range(1, L + 1)))
        print("      mutual kNN " + "  ".join(f"{100*v:6.1f}%" for v in mk.mean(0)))
        print("      transfer   " + "  ".join(f"{100*tf[:, l, l].mean():6.1f}%" for l in range(L)))
        best = np.unravel_index(tf.mean(0).argmax(), (L, L))
        print(f"      best cross-layer pair: A{best[0]+1} -> B{best[1]+1} "
              f"at {100*tf.mean(0)[best]:.1f}%\n")


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    e1()
    e2()
    e3()
