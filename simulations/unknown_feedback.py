"""Delay-aware RL for switched processes whose active mode and delay are not measured.

What the controller knows: the equations of every subsystem, the delay bounds, the measured
state and its own past commands. What it does not know: which mode is active, when the mode
changes, and which stored command the actuator applies.

After each sample the last transition is compared with the prediction of every (mode, delay)
pair. The closest pair is the estimate. The last five mode estimates and the last delay
estimate weight a prediction of the state at which a new command can first act. A feedback
with a few coefficients acts on this predicted state. The coefficients are learned.

Parameters: w[0:2] linear gain, w[2:5] gain on (r1^2, r1 r2, r2^2), w[7:11] gain on (r1^3, r1^2 r2, r1 r2^2, r2^3), w[5] forgetting factor of
the mode memory, w[6] confidence in the delay estimate, w[11] threshold of the certified layer divided by c.

Certified layer: before the command is issued it is projected onto the interval on which the successor of every
(mode, age) pair contracts in the node norm of design.json. After the measurement the previous pair is kept if its excess
residual fits in the unused contraction margin; otherwise the closest pair is chosen. The node stores the last two
selected modes (CSTR) or nothing (bioreactor).
"""
import json
import math
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from numba import njit
from delay_feedback import BASE, BOUNDS, FAMILIES, SEEDS, TEST, VAL, batches, penalty, rhs
from plant_models import make_plant
from unknown_scenarios import STATE_LIMITS, standard_scenarios

RESULTS = BASE/"unknown_results"


def full_speed():
    """Windows slows hidden background processes; ask for normal scheduling of this process only."""
    import ctypes
    import sys
    if sys.platform != "win32":
        return

    class S(ctypes.Structure):
        _fields_ = [("V", ctypes.c_ulong), ("C", ctypes.c_ulong), ("S", ctypes.c_ulong)]
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    s = S(1, 1, 0)
    k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(s), ctypes.sizeof(s))


full_speed()
METHODS = ("SAC", "PPO", "DDPG", "Predictor LQR", "Delay-aware RL")
MEMORY = 5
TOL = 0.
LOCAL, NONLINEAR = np.array([0, 1, 5, 6]), np.array([2, 3, 4, 7, 8, 9, 10, 11])
START = np.array([0., 0., 0., 0., 0., .5, .5, 0., 0., 0., 0., .2])
WIDTH = np.array([2., 2., 1., 1., 1., .25, .25, 1., 1., 1., 1., .18])
THRESHOLD = (.02, 2.)
PARAMS = len(START)


# ------------------------------------------------------------------ process and estimator
@njit(nogil=True)
def rk4(a, b, u, p, cstr, n):
    h = (.1 if cstr else .5)/n
    for _ in range(n):
        i, j = rhs(a, b, u, p, cstr)
        k, l = rhs(a+h*i/2, b+h*j/2, u, p, cstr)
        r, s = rhs(a+h*k/2, b+h*l/2, u, p, cstr)
        t, v = rhs(a+h*r, b+h*s, u, p, cstr)
        a += h*(i+2*k+2*r+t)/6
        b += h*(j+2*l+2*s+v)/6
    return a, b


@njit(nogil=True)
def flow(a, b, c, p, cstr):
    """State after one sample for the normalised input c. Hot reactor steps are refined."""
    u = 300+30*c if cstr else .3+.3*c
    x, y = rk4(a, b, u, p, cstr, 12 if cstr else 8)
    if cstr and not (max(b, y) <= 380 and abs(y-b) <= 20):
        return rk4(a, b, u, p, cstr, 1200)
    return x, y


@njit(nogil=True)
def identify(a0, b0, a1, b1, q, params, cstr, scales, mode, age, tol):
    """(mode, age) whose prediction is closest to the new measurement.

    If several pairs explain it equally well, the previous pair, mode or age is kept.
    """
    lo = len(q)-1
    r = np.zeros((2, 2))
    for m in range(2):
        for i in range(2):
            x, y = flow(a0, b0, q[lo-1+i], params[m], cstr)
            r[m, i] = math.sqrt(((x-a1)/scales[0])**2+((y-b1)/scales[1])**2)
            if not r[m, i] < 1e9:
                r[m, i] = 1e9
    best = r.min()+tol
    i = age-lo
    if mode and r[mode-1, i] <= best:
        return mode, age
    if mode and r[mode-1].min() <= best:
        return mode, lo+int(r[mode-1].argmin())
    if mode and r[:, i].min() <= best:
        return 1+int(r[:, i].argmin()), age
    k = int(r.argmin())
    return 1+k//2, lo+k % 2


# ---------------------------------------------------------------------------- controller
@njit(nogil=True)
def weights(memory, age, lo, forget, trust):
    """Weight of mode 1 and of the smaller age. Zeros in memory and age mean no estimate yet."""
    top, bottom, w = 0., 0., 1.
    for m in memory:
        if m:
            top += w*(m == 1)
            bottom += w
        w *= forget
    first = top/bottom if bottom else .5
    low = .5 if age == 0 else .5*(1-trust)+(trust if age == lo else 0.)
    return first, low


@njit(nogil=True)
def arrival(a, b, q, first, low, params, cstr, limits):
    """Predicted state at the first sample on which the new command can act."""
    lo = len(q)-1
    for j in range(lo):
        s = t = 0.
        for m in range(2):
            pm = first if m == 0 else 1-first
            for i in range(2):
                weight = pm*(low if i == 0 else 1-low)
                if weight > 0.:
                    x, y = flow(a, b, q[lo+i-j-1], params[m], cstr)
                    s += weight*min(max(x, limits[0, 0]), limits[1, 0])
                    t += weight*min(max(y, limits[0, 1]), limits[1, 1])
        a, b = s, t
    return a, b


@njit(nogil=True)
def action(w, a, b, q, memory, age, params, cstr, target, scales, limits, predict):
    """Normalised command in (-1, 1)."""
    if predict:
        first, low = weights(memory, age, len(q)-1, w[5], w[6])
        a, b = arrival(a, b, q, first, low, params, cstr, limits)
    x, y = (a-target[0])/scales[0], (b-target[1])/scales[1]
    z = w[0]*x+w[1]*y+w[2]*x*x+w[3]*x*y+w[4]*y*y
    for i in range(len(w)-PARAMS):            # optional gains on the stored commands
        z += w[PARAMS+i]*q[i]
    return math.tanh(z+w[7]*x*x*x+w[8]*x*x*y+w[9]*x*y*y+w[10]*y*y*y)


@njit(nogil=True)
def stage(a, b, v, target, band):
    x, y = (a-target[0])/band[0], (b-target[1])/band[1]
    return min(8., penalty(x/5)+penalty(y/5)+.1*(penalty(x)+penalty(y)))+.15*v*v


@njit(nogil=True)
def shift(values, new):
    for h in range(len(values)-1, 0, -1):
        values[h] = values[h-1]
    values[0] = new


# ------------------------------------------------------------------------ certified layer
def layer_data(plant):
    d = json.loads((BASE/"design.json").read_text())[plant.name]
    return np.array(d["P"]), d["gamma"], d["beta"], float(d["c_max"])


@njit(nogil=True)
def quad(P, z):
    out = 0.
    for i in range(len(z)):
        for j in range(len(z)):
            out += z[i]*P[i, j]*z[j]
    return max(0., out)


@njit(nogil=True)
def child(node, mode, cstr):
    """Node after selecting mode. CSTR nodes (newest, older) are ordered (1,1), (1,2), (2,1), (2,2)."""
    return 2*(mode-1)+node//2 if cstr else 0


@njit(nogil=True)
def candidates(a, b, q, params, cstr, target, scales):
    """Scaled successor z+ of every pair k = (mode 1+k//2, age lo+k%2), with the new command slot left at zero."""
    n, lo = len(q), len(q)-1
    rows = np.zeros((4, n+2))
    for k in range(4):
        x, y = flow(a, b, q[lo-1+k % 2], params[k//2], cstr)
        rows[k, 0], rows[k, 1] = (x-target[0])/scales[0], (y-target[1])/scales[1]
        rows[k, 3:] = q[:-1]
    return rows


@njit(nogil=True)
def augmented(a, b, q, target, scales):
    z = np.empty(len(q)+2)
    z[0], z[1] = (a-target[0])/scales[0], (b-target[1])/scales[1]
    z[2:] = q
    return z


@njit(nogil=True)
def interval(rows, P, node, bound, cstr):
    """Commands in [-1, 1] for which every successor has node norm at most bound; empty if low > high."""
    low, high = -1., 1.
    for k in range(4):
        Q, row = P[child(node, 1+k//2, cstr)], rows[k]
        cross = 0.
        for j in range(len(row)):
            cross += row[j]*Q[2, j]
        centre = -cross/Q[2, 2]
        rad2 = centre*centre+(bound*bound-quad(Q, row))/Q[2, 2]
        if not math.isfinite(rad2) or rad2 < 0:
            return 1., -1.
        low, high = max(low, centre-math.sqrt(rad2)), min(high, centre+math.sqrt(rad2))
        if low > high:
            return 1., -1.
    return low, high


@njit(nogil=True)
def choose(rows, a1, b1, v, P, node, bound, c, filtered, mode, age, tol, cstr, target, scales):
    """Selected pair after the measurement and the margin of the measured successor.

    The previous pair is kept if its residual is minimal or, on a filtered step, if its predicted norm plus c times its
    excess residual is at most beta V. Otherwise the minimal pair is chosen with the tie rule of identify().
    """
    lo = len(rows[0])-3
    e1, e2 = (a1-target[0])/scales[0], (b1-target[1])/scales[1]
    r = np.empty(4)
    for k in range(4):
        r[k] = math.sqrt((rows[k, 0]-e1)**2+(rows[k, 1]-e2)**2)
        if not r[k] < 1e9:
            r[k] = 1e9
    floor = r.min()
    best = floor+tol
    keep = False
    if mode:
        k = 2*(mode-1)+age-lo
        if r[k] <= best:
            keep = True
        elif filtered:
            row = rows[k].copy()
            row[2] = v
            keep = math.sqrt(quad(P[child(node, mode, cstr)], row))+c*(r[k]-floor) <= bound
    if not keep:
        i = age-lo
        if mode and min(r[2*(mode-1)], r[2*(mode-1)+1]) <= best:
            age = lo+int(np.argmin(r[2*(mode-1):2*mode]))
        elif mode and min(r[i], r[2+i]) <= best:
            mode = 1 if r[i] <= r[2+i] else 2
        else:
            k = int(np.argmin(r))
            mode, age = 1+k//2, lo+k % 2
    return mode, age, child(node, mode, cstr), floor


@njit(nogil=True)
def trial_costs(w, modes, ages, states, params, cstr, target, scales, band, limits, n, local, predict,
                P, gamma, beta, c, layer):
    """Training cost of every trial and the number of transitions."""
    out, count = np.zeros(len(states)), 0
    for j in range(len(states)):
        a, b = states[j]
        q, memory = np.zeros(3 if cstr else 8), np.zeros(MEMORY, np.int64)
        mode = age = node = 0
        for k in range(n):
            v = action(w, a, b, q, memory, age, params, cstr, target, scales, limits, predict)
            rows = candidates(a, b, q, params, cstr, target, scales)
            V = math.sqrt(quad(P[node], augmented(a, b, q, target, scales)))
            low, high = interval(rows, P, node, gamma*V, cstr)
            filtered = layer and low <= high and V <= c*w[11]
            if filtered:
                v = min(high, max(low, v))
            x, y = flow(a, b, q[ages[j, k]-1], params[modes[j, k]-1], cstr)
            count += 1
            if not (limits[0, 0] <= x <= limits[1, 0] and limits[0, 1] <= y <= limits[1, 1]):
                out[j] += 9*(n-k)+50
                break
            out[j] += stage(x, y, v, target, band)
            if k == n-1:
                g, h = (x-target[0])/band[0], (y-target[1])/band[1]
                out[j] += min(50., (50 if local else 2)*(g*g+h*h))
            mode, age, node, _ = choose(rows, x, y, v, P, node, beta*V, c, filtered, mode, age, TOL, cstr, target, scales)
            shift(memory, mode)
            shift(q, v)
            a, b = x, y
    return out, count


# ------------------------------------------------------------------------------ learning
def plant_data(plant):
    return (np.array(list(plant.mode_params.values())), plant.name == "cstr", plant.x_star, plant.x_scale,
            plant.band, np.array(STATE_LIMITS[plant.name]))


def paired_change(cost, weight):
    """Paired criterion against the incumbent in row zero."""
    diff = (cost-cost[:1]).reshape(len(cost), -1, 2)
    return (1-weight)*diff.mean(axis=(1, 2))+weight*diff.max(axis=2).mean(axis=1)


def trials(plant, rng, local, count):
    """Training trials. In the second stage, the free delay of every third pair is held at the upper bound."""
    out = batches(plant, rng, local, count)
    if not local:
        out[1][0:2*count:6] = BOUNDS[plant.name][1]
    return out


def population_cost(pop, trials, plant, n, local, predict, layer=True):
    results = [trial_costs(w, *trials, *plant_data(plant), n, local, predict, *layer_data(plant), layer) for w in pop]
    return np.stack([r[0] for r in results]), sum(r[1] for r in results)


def fit(name, seed, iterations=(30, 40), draws=(30, 14), pairs=(3, 12), fixed=None, weight=.2, predict=True, layer=True,
        register=False):
    """Two-stage paired search from zero gains. fixed maps a parameter index to a constant.

    Candidates are ranked by the paired criterion. The first stage learns the linear gain and the memory weights without
    the layer; the second stage learns the nonlinear terms and the threshold of the layer with the layer in the loop.
    """
    plant = make_plant(name)
    fixed = fixed or {}
    extra = BOUNDS[name][1] if register else 0       # gains on the stored commands, learned in the first stage
    start, width = np.r_[START, np.zeros(extra)], np.r_[WIDTH, np.ones(extra)]
    first = np.r_[LOCAL, PARAMS+np.arange(extra)].astype(int)
    second = NONLINEAR if layer else NONLINEAR[:-1]
    theta = start.copy()
    for i, value in fixed.items():
        theta[i] = value
    steps, curve = 0, []
    for local in (True, False):
        size, count = (draws[0], pairs[0]) if local else (draws[1], pairs[1])
        active = np.array([i for i in (first if local else second) if i not in fixed])
        if not len(active):
            continue
        rng = np.random.default_rng((528800 if local else 217511)+seed)
        mean, cov = start[active], np.diag(width[active]**2)
        floor = .0003*np.diag(width[active]**2) if local else .003*np.eye(len(active))
        check = trials(plant, np.random.default_rng(VAL+int(local)), local, 24 if local else 60)[:3]
        for g in range(iterations[0 if local else 1]):
            pop = np.tile(theta, (size+2, 1))
            pop[1, active] = mean
            pop[2:, active] = rng.multivariate_normal(mean, cov, size=size)
            pop[:, 5:7] = np.clip(pop[:, 5:7], 0., 1.)
            pop[:, 11] = np.clip(pop[:, 11], *THRESHOLD)
            # The layer acts near the operating point and would hide the linear gain, so it is off in the first stage.
            raw, used = population_cost(pop, trials(plant, rng, local, count)[:3], plant, 30 if local else 52, local, predict,
                                        layer and not local)
            steps += used
            rank = np.argsort(paired_change(raw, weight), kind="stable")
            elite = pop[rank[:5]][:, active]
            mean = .15*mean+.85*elite.mean(axis=0)
            cov = .3*cov+.7*np.atleast_2d(np.cov(elite.T))+floor
            if (g+1) % 5 == 0:
                choices = np.stack([theta, pop[rank[0]], theta, pop[rank[1]], pop[rank[2]]])
                choices[2, active] = mean
                choices[:, 5:7] = np.clip(choices[:, 5:7], 0., 1.)
                choices[:, 11] = np.clip(choices[:, 11], *THRESHOLD)
                loss, validation = population_cost(choices, check, plant, 72 if local else 60, local, predict, layer and not local)
                risk = paired_change(loss, weight)
                best = int(np.argsort(risk, kind="stable")[0])
                theta = choices[best].copy()
                mean = .85*mean+.15*theta[active]
                curve.append(dict(local=local, generation=g+1, training_steps=steps, validation_scores=risk.tolist(),
                                  selected=best, weights=theta.tolist(), validation_steps=validation))
    return theta, steps, curve


def train(name, seed):
    if (RESULTS/f"{name}_{seed}.json").exists():
        return
    theta, steps, curve = fit(name, seed)
    assert steps <= 983040
    (RESULTS/f"{name}_{seed}.json").write_text(json.dumps(dict(plant=name, seed=seed, steps=steps, weights=theta.tolist(),
                                                               curve=curve), indent=2))
    print(name, seed, steps, theta.round(3), flush=True)


# ---------------------------------------------------------- common evaluation of all methods
class Context:
    """Information available to every controller at one sample, for a batch of runs."""
    def __init__(self, plant, states):
        size = len(states)
        self.plant, self.depth = plant, BOUNDS[plant.name][1]
        self.z = np.array(states, float)
        self.q = np.zeros((size, self.depth))
        self.memory = np.zeros((size, MEMORY), np.int64)
        self.age = np.zeros(size, np.int64)

    def observation(self, rows):
        return np.stack([encode(self.plant, self.z[i], self.q[i], self.memory[i], self.age[i]) for i in rows])


def encode(plant, z, q, memory, age):
    """Input of the neural controllers: error, register, estimates and five-step memory."""
    lo = len(q)-1
    r = np.clip((z-plant.x_star)/plant.x_scale, -5, 5)
    modes = (np.asarray(memory)[:, None] == np.array([1, 2])).ravel()
    ages = np.array([age == lo, age == lo+1])
    return np.concatenate((r, q, [q[age-1] if age else 0.], ages, modes)).astype(np.float32)


class Feedback:
    def __init__(self, w, predict=True, layer=True):
        self.w, self.predict = np.asarray(w, float), predict
        self.layer = layer and len(self.w) > 11

    def __call__(self, c, rows):
        params, cstr, target, scales, _, limits = plant_data(c.plant)
        return np.array([action(self.w, *c.z[i], c.q[i], c.memory[i], c.age[i], params, cstr, target, scales,
                                limits, self.predict) for i in rows])


class PredictorLQR:
    """Known equations of the estimated mode, rolled over the estimated delay."""
    def __init__(self, plant):
        self.gains = {(m, d): plant.lqr(m, d)[0][0] for m in plant.mode_params for d in BOUNDS[plant.name]}

    def __call__(self, c, rows):
        p = c.plant
        params, cstr = plant_data(p)[:2]
        out = []
        for i in rows:
            m, d = int(c.memory[i, 0]) or 1, int(c.age[i]) or c.depth-1
            a, b = c.z[i]
            for j in range(d):
                a, b = flow(a, b, c.q[i, d-1-j], params[m-1], cstr)
            v = -self.gains[m, d]@(np.array([a, b])-p.x_star)/p.u_span
            out.append(np.clip(np.nan_to_num(v, nan=0.), -1., 1.))
        return np.array(out)


class Neural:
    def __init__(self, model):
        self.model = model

    def __call__(self, c, rows):
        return np.clip(self.model.predict(c.observation(rows), deterministic=True)[0].ravel().astype(float), -1., 1.)


def rollout(controller, plant, cases, noise=0., seed=0):
    """Run all scenarios. noise is the standard deviation of the scaled measurement error."""
    params, cstr, target, scales, band, limits = plant_data(plant)
    n, size = plant.N, len(cases)
    rng = np.random.default_rng(seed)
    errors = noise*scales*rng.standard_normal((n+1, size, 2))
    x = np.array([c.initial_state for c in cases], float)
    c = Context(plant, x+errors[0])
    mode = np.zeros(size, np.int64)
    out = [dict(x=[x[i].copy()], issued=[0.], applied=[], mode_hat=[], age_hat=[], cost=0., failed=False, proposed=[], V=[],
                filtered=0, changed=0, margin=0, inside=0, gap=-np.inf) for i in range(size)]
    layer = getattr(controller, "layer", False)
    if layer:
        P, gamma, beta, cmax = layer_data(plant)
        node = np.zeros(size, np.int64)
        radius = json.loads((BASE/"design.json").read_text())[plant.name]["radius"]
    active = list(range(size))
    for k in range(n):
        if not active:
            break
        v = controller(c, active)
        alive = []
        for i, u in zip(active, v):
            case, r = cases[i], out[i]
            if layer:
                rows = candidates(*c.z[i], c.q[i], params, cstr, target, scales)
                V = math.sqrt(quad(P[node[i]], augmented(*c.z[i], c.q[i], target, scales)))
                low, high = interval(rows, P, node[i], gamma*V, cstr)
                filtered = low <= high and V <= cmax*controller.w[11]
                r["proposed"].append(u)
                r["V"].append(V)
                if filtered:
                    u = min(high, max(low, u))
                r["filtered"] += filtered
                r["changed"] += abs(u-r["proposed"][-1]) > 1e-10
                r["inside"] += V <= radius
            applied = c.q[i, case.ages[k]-1]
            new = np.array(flow(*x[i], applied, params[case.modes[k]-1], cstr))
            r["x"].append(new)
            r["issued"].append(u)
            r["applied"].append(applied)
            if not np.all((new >= limits[0]) & (new <= limits[1])):
                r["failed"] = True
                r["cost"] += 9*(n-k)
                continue
            r["cost"] += stage(*new, u, target, band)
            z = new+errors[k+1, i]
            if layer:
                mode[i], c.age[i], nxt, floor = choose(rows, *z, u, P, node[i], beta*V, cmax, filtered, mode[i], c.age[i],
                                                        TOL+3*noise, cstr, target, scales)
                kk = 2*(mode[i]-1)+c.age[i]-(c.depth-1)
                sel = math.sqrt((rows[kk, 0]-(z[0]-target[0])/scales[0])**2+(rows[kk, 1]-(z[1]-target[1])/scales[1])**2)
                r["margin"] += sel > floor+1e-13
                if filtered:              # Lemma: V at the selected node of the measured successor <= beta V + c r*
                    nz = augmented(*z, np.r_[u, c.q[i][:-1]], target, scales)
                    r["gap"] = max(r["gap"], math.sqrt(quad(P[nxt], nz))-beta*V-cmax*floor)
                node[i] = nxt
            else:
                mode[i], c.age[i] = identify(*c.z[i], *z, c.q[i], params, cstr, scales, mode[i], c.age[i], TOL+3*noise)
            r["mode_hat"].append(mode[i])
            r["age_hat"].append(c.age[i])
            shift(c.memory[i], mode[i])
            shift(c.q[i], u)
            x[i], c.z[i] = new, z
            alive.append(i)
        active = alive
    for r, case in zip(out, cases):
        for key in ("x", "issued", "applied", "mode_hat", "age_hat", "proposed", "V"):
            r[key] = np.array(r[key])
        outside = np.flatnonzero(np.any(np.abs(r["x"]-target) > band, axis=1))
        last = outside[-1]+1 if len(outside) else 0
        r["settling"] = last*plant.dt if not r["failed"] and last <= n-10 else np.nan
        r["mean_cost"] = r["cost"]/n
        m = len(r["mode_hat"])
        r["correct_mode"] = float(np.mean(r["mode_hat"] == case.modes[:m])) if m else np.nan
        r["correct_age"] = float(np.mean(r["age_hat"] == case.ages[:m])) if m else np.nan
    return out


def summary(runs):
    settled = [r["settling"] for r in runs if np.isfinite(r["settling"])]
    return dict(runs=len(runs), settled=len(settled), violations=sum(r["failed"] for r in runs),
                filtered=sum(r["filtered"] for r in runs), changed=sum(r["changed"] for r in runs),
                margin=sum(r["margin"] for r in runs), entered=sum(r["inside"] > 0 for r in runs),
                mean_cost=float(np.mean([r["mean_cost"] for r in runs])),
                median_settling=float(np.median(settled)) if settled else np.nan,
                correct_mode=float(np.nanmean([r["correct_mode"] for r in runs])),
                correct_age=float(np.nanmean([r["correct_age"] for r in runs])))


def benchmark_cases(plant, seed):
    """Main scenarios, and scenarios in which every mode has its own delay."""
    bounds = BOUNDS[plant.name]
    joint = [replace(case, ages=np.where(case.modes == m, *bounds), delay_pattern=f"short_in_mode_{m}")
             for case in standard_scenarios(plant, bounds, TEST+2*seed+1, 5) if case.delay_pattern == "iid" for m in (1, 2)]
    return {"main": list(standard_scenarios(plant, bounds, TEST+2*seed, 5)), "joint": joint}


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    with Pool(6) as pool:
        pool.starmap(train, [(name, seed) for name in BOUNDS for seed in SEEDS], chunksize=1)
