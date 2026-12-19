"""Local synthesis and independent checks for the two scaled plants.

python design.py              check the saved design (NumPy and SciPy)
python design.py --synthesize solve afresh, verify, then save (also CVXPY, Clarabel)

The verification uses the saved matrices, not solver status. A rational
positive-definiteness check supplements the floating-point edge norms.
See bounds_notes.md for the analytic estimates used in that check.
"""
import argparse
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh

OUTPUT = Path(__file__).with_name("design.json")
ALPHA = 1e-5
# Dimension, number of RK4 steps, rate cap, norm cap, quadratic bound, P-radius.
SPEC = {"cstr": (5, 12, 0.995, 25, 9.0, 1e-5),
        "bio": (10, 8, 0.94, 12, 1.6, 0.0015)}


def nodes(name):
    return list(product((1, 2), repeat=2)) if name == "cstr" else [()]


def scaled_generators(name):
    """Delta times the augmented continuous Jacobian for [x1, x2, held u].

    All entries are rational. The bio equilibrium uses a rational enclosure
    center, whose effect on the sampled blocks is covered by the error budget.
    """
    if name == "cstr":
        heat = Q(50000, 239)
        cooling = heat / 100
        scale = np.array([Q(1, 2), 20, 30], dtype=object)
        dt = Q(1, 10)
        matrices = [[[-q-1, -Q(1, 28), 0],
                     [heat, -q + heat/28 - cooling, cooling], [0, 0, 0]]
                    for q in (Q(1, 2), Q(2))]
    else:
        S = Q("1.5122427434350452")
        D, a, b, c = Q(".3"), Q(".53"), Q(".12"), Q(".4545")
        poly = lambda t: D*c*t*t + (D-a)*t + D*b
        assert poly(S-Q("1e-14")) < 0 < poly(S+Q("1e-14"))
        X = Q(2, 5)*(4-S)
        deriv = a*(b-c*S*S)/(b+S+c*S*S)**2
        scale = np.array([Q(1, 2), 1, D], dtype=object)
        dt = Q(1, 2)
        matrices = [[[0, X*deriv, -X], [-D/Y, -D-X*deriv/Y, X/Y], [0, 0, 0]]
                    for Y in (Q(2, 5), Q(1, 2))]
    return [dt*np.array(J, dtype=object)*scale[None, :]/scale[:, None]
            for J in matrices]


def sampled(name, method):
    """Rational approximations of the top two rows, error < 1e-12 in norm."""
    steps = 1 if method == "zoh" else SPEC[name][1]
    degree = 20 if method == "zoh" else 4
    result = {}
    for mode, H in enumerate(scaled_generators(name), 1):
        assert sum(t*t for t in H.flat) < 1
        eye = np.eye(3, dtype=object) * Q(1)
        T = eye
        for i in range(degree, 0, -1):
            T = eye + (H @ T) / (steps*i)
        # T is the RK4 stability polynomial for a substep or a Taylor
        # approximation of the exponential. Round only after powering.
        block = np.linalg.matrix_power(T, steps)[:2]
        result[mode] = np.array([[round(value, 16) for value in row] for row in block],
                                dtype=object)
    return result


def transitions(name, blocks):
    n = SPEC[name][0]
    states = nodes(name)
    for i, m, d in product(range(len(states)), (1, 2), (n-3, n-2)):
        j = states.index((m, states[i][0])) if states[i] else 0
        A = np.zeros((n, n), dtype=object)
        A[:2, [0, 1, 1+d]] = blocks[m]
        A[3:, 2:-1] = np.eye(n-3, dtype=int)
        yield i, j, m, d, A


def synthesize(name):
    import cvxpy as cp
    n, _, rate, cap, _, _ = SPEC[name]
    X = [cp.Variable((n, n), symmetric=True) for _ in nodes(name)]
    Y = [cp.Variable((1, n)) for _ in nodes(name)]
    B = np.eye(n)[:, [2]]
    cons = [x << np.eye(n) for x in X] + [x >> np.eye(n)/cap**2 for x in X]
    for i, j, _, _, A in transitions(name, sampled(name, "zoh")):
        W = (A.astype(float) @ X[i] + B @ Y[i])/rate
        cons.append(cp.bmat([[X[i], W.T], [W, X[j]]]) >> 1e-6*np.eye(2*n))
    problem = cp.Problem(cp.Minimize(0), cons)
    problem.solve(solver="CLARABEL", max_threads=1)
    if any(x.value is None for x in X):
        raise RuntimeError(f"No solution for {name}, status {problem.status}")
    P = np.array([np.linalg.inv(x.value) for x in X])
    P = (P + P.transpose(0, 2, 1))/2
    K = np.stack([(y.value @ p).ravel() for y, p in zip(Y, P)])
    # Unit lower eigenvalue with tiny upward padding for data serialization.
    P *= (1 + 1e-12)/np.linalg.eigvalsh(P).min()
    return K, P


def positive(H):
    """Exact Schur complements for a rational symmetric matrix."""
    assert np.array_equal(H, H.T)
    while len(H):
        assert H[0, 0] > 0, "positive-definiteness check failed"
        H = H[1:, 1:] - np.outer(H[1:, 0], H[0, 1:])/H[0, 0]


def verify(name, K, P):
    n, steps, rate, cap, L2, radius = SPEC[name]
    count = len(nodes(name))
    assert P.shape == (count, n, n) and K.shape == (count, n)
    assert np.all(np.isfinite(P)) and np.all(np.isfinite(K))
    R = np.vectorize(Q.from_float, otypes=[object])
    p, k = R(P), R(K)
    I = np.eye(n, dtype=object)*Q(1)
    for H in p:
        positive(H-I)
        positive(cap**2*I-H)
    for row in k:
        assert row @ row < 100
    gains = {}
    for method in ("zoh", "rk4"):
        edge_gains = []
        for i, j, _, _, M in transitions(name, sampled(name, method)):
            M[2] = k[i]
            assert sum(t*t for t in M.flat) < 100
            positive(Q(str(rate))**2*p[i] - M.T @ p[j] @ M - Q("1e-7")*I)
            A = M.astype(float)
            edge_gains.append(np.sqrt(eigvalsh(A.T @ P[j] @ A, P[i])[-1]))
        gains[method] = float(max(edge_gains))
    kappa = max(gains.values())
    assert kappa < rate
    r, a, b, rho = [Q(str(x)) for x in (rate, ALPHA, L2, radius)]
    beta = (1+r+cap*a)/2
    gamma = beta-cap*a
    assert r+cap*b*rho < gamma < beta < 1
    assert 3*rho < Q(".05") and 10*rho < 1
    return dict(K=K.tolist(), P=P.tolist(), nodes=nodes(name), rk4_steps=steps,
                kappa=kappa, kappa_zoh=gains["zoh"], kappa_rk4=gains["rk4"],
                rate=rate, c_max=cap, c=float(np.sqrt(np.linalg.eigvalsh(P).max())),
                alpha=ALPHA, beta=float(beta), gamma=float(gamma), L2=L2, radius=radius)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthesize", action="store_true")
    args = parser.parse_args()
    originals = {} if args.synthesize else json.loads(OUTPUT.read_text(encoding="utf-8"))
    result = {}
    for name in SPEC:
        if args.synthesize:
            K, P = synthesize(name)
        else:
            K, P = np.array(originals[name]["K"]), np.array(originals[name]["P"])
        row = verify(name, K, P)
        if not args.synthesize:
            for key, value in row.items():
                if key == "nodes":
                    assert originals[name][key] == [list(node) for node in value]
                else:
                    np.testing.assert_allclose(originals[name][key], value, atol=1e-12, rtol=1e-12)
        result[name] = row
        print(name, {k: v for k, v in row.items() if k not in ("K", "P")})
    if args.synthesize:
        OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
