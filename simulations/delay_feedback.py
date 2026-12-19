"""Direct policy search for delayed switched processes. Run train, then evaluate."""
from pathlib import Path
from dataclasses import replace
from scipy.integrate import solve_ivp
from itertools import product
import argparse
import json
import hashlib
import math
import numpy as np
from numba import njit
import plant_models
from plant_models import make_plant, make_signal, CSTR
from variable_delay_environment import make_delay_trace

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "feedback_results"
BOUNDS = {"cstr": (2,3), "bio": (7,8)}
SEEDS = (1,2,3)
METHODS = ("SAC", "PPO", "DDPG", "Predictor LQR", "Delay-aware RL")
FAMILIES = ("periodic", "adt", "arbitrary")
VAL, TEST = 574615, 682791

PRODUCTS = ((0,0),(0,1),(1,1),(2,1),(2,0))
LOCAL = slice(0,6)        # shared and mode-dependent gains on (error, pooled command)
NONLINEAR = slice(6,16)   # shared and mode-dependent gains on the products

def pooled_command(register, age, min_age):
    """Mean deviation over the commands that can act before a new command arrives.

    The register has shape (maximum age, inputs), newest first and normalised.
    """
    slots = np.asarray(register, float)
    depth = len(slots)
    if not 1 <= min_age <= age <= depth:
        raise ValueError("Check the delay bounds and the reported age")
    total = slots[age-1].copy()
    for j in range(1, min_age):
        total += slots[min_age-j-1:depth-j].mean(axis=0)
    return total/min_age

def general_command(state, target, state_scale, u_star, u_min, u_max, register,
                    age, min_age, mode_code, G, H, products):
    """Issue a physical command. No process dynamics or future signals are used.

    mode_code is the vector s(mode). G acts on (z, s kron z) and H on (q, s kron q),
    where z joins the scaled error with the pooled command and q lists its products.
    """
    u_star, u_min, u_max = [np.atleast_1d(np.asarray(v, float)) for v in (u_star, u_min, u_max)]
    span = (u_max-u_min)/2
    if np.any(u_star <= u_min) or np.any(u_star >= u_max) or np.any(np.asarray(state_scale) <= 0):
        raise ValueError("Check the target, scales and input limits")
    code = np.atleast_1d(np.asarray(mode_code, float))
    b = (np.asarray(register, float)-u_star)/span
    z = np.concatenate(((np.asarray(state)-target)/state_scale, pooled_command(b, age, min_age)))
    q = np.array([z[i]*z[j] for i,j in products])
    value = G @ np.r_[z, np.kron(code, z)] + H @ np.r_[q, np.kron(code, q)]
    return np.clip(u_star+span*np.tanh(value), u_min, u_max)


class CheckedCSTR(CSTR):
    """Refine hot or rapidly changing steps in plant and predictor evaluations."""
    def flow(self, x, u, m):
        y = super().flow(x, u, m)
        if (not self.admissible(y) or max(x[1], y[1]) > 380
                or abs(y[1]-x[1]) > 20):
            result = solve_ivp(lambda t, z: self.rhs(*z, u, m), (0., self.dt), x,
                               method="DOP853", rtol=1e-10, atol=1e-12)
            if not result.success:
                raise RuntimeError(result.message)
            y = result.y[:, -1]
        return y


@njit
def action(w, x, y, b, d, m):
    """Scalar-input form for two adjacent ages. The mode code m is -1 or 1."""
    lo = len(b)-1
    pool = b[d-1]
    for j in range(1,lo):
        pool += .5*(b[lo-j-1]+b[lo-j])
    pool /= lo
    score = (w[0]+m*w[3])*x+(w[1]+m*w[4])*y+(w[2]+m*w[5])*pool
    score += (w[6]+m*w[11])*x*x+(w[7]+m*w[12])*x*y+(w[8]+m*w[13])*y*y
    score += (w[9]+m*w[14])*pool*y+(w[10]+m*w[15])*pool*x
    return math.tanh(score)

class Feedback:
    def __init__(self, weights, depth):
        self.w, self.depth = weights, depth

    def predict(self, obs, deterministic=True):
        result = []
        p = self.depth+3
        for o in obs:
            m = o[p+1]-o[p]
            d = self.depth-1+int(o[p+3])
            result.append(action(self.w, o[0], o[1], o[2:2+self.depth], d, m))
        return np.array(result)[:,None], None

class Predictor:
    """Known nonlinear flow with frozen current mode and command age."""
    def __init__(self, plant, bounds):
        self.plant, self.depth = plant, bounds[1]
        self.gains = {(m,d): plant.lqr(m,d)[0][0] for m in plant.mode_params for d in bounds}

    def predict(self, obs, deterministic=True):
        p, plant = 3+self.depth, self.plant
        result = []
        for o in obs:
            m, d = int(o[p+1])+1, self.depth-1+int(o[p+3])
            pred = plant.predictor(o[:2].astype(float)*plant.x_scale,
                                   o[2:2+d][::-1].astype(float)*plant.u_span, m)
            result.append(np.clip(-self.gains[m,d]@pred/plant.u_span,-1.,1.))
        return np.asarray(result)[:,None], None

# Compiled training environment. The policy sees scaled measurements only.
@njit
def rhs(a,b,u,p,cstr):
    if cstr:
        rate = math.exp(25.-8750./max(250.,b))*a
        return p[0]/100*(p[1]-a)-rate, p[0]/100*(p[2]-b)+50000/239*rate+50000/23900*(u-b)
    s = max(0.,b)
    rate = .53*s/(.12+s+.4545*s*s)
    return (rate-u)*a, u*(p[0]-b)-rate*a/p[1]

@njit
def advance(a,b,u,p,cstr):
    n = 12 if cstr else 8
    h = (.1 if cstr else .5)/n
    for _ in range(n):
        i,j = rhs(a,b,u,p,cstr)
        k,l = rhs(a+h*i/2,b+h*j/2,u,p,cstr)
        r,s = rhs(a+h*k/2,b+h*l/2,u,p,cstr)
        t,v = rhs(a+h*r,b+h*s,u,p,cstr)
        a += h*(i+2*k+2*r+t)/6
        b += h*(j+2*l+2*s+v)/6
    return a,b

@njit
def penalty(t):
    return math.sqrt(1+t*t)-1

@njit(nogil=True)
def scores(pop, modes, ages, states, params, cstr, target, scales, band, limits, n, local):
    scores = np.zeros((len(pop),len(states)))
    counts = np.zeros_like(scores)
    for i,w in enumerate(pop):
        for j,state in enumerate(states):
            a,b = state
            q = np.zeros(3 if cstr else 8)
            for k in range(n):
                m,d = modes[j,k],ages[j,k]
                v = action(w,(a-target[0])/scales[0],(b-target[1])/scales[1],q,d,2*m-3)
                u = 300+30*q[d-1] if cstr else .3+.3*q[d-1]
                a,b = advance(a,b,u,params[m-1],cstr)
                counts[i,j] += 1
                if not (limits[0,0]<=a<=limits[1,0] and limits[0,1]<=b<=limits[1,1]):
                    scores[i,j] += 9*(n-k)+50
                    break
                x,y = (a-target[0])/band[0],(b-target[1])/band[1]
                scores[i,j] += min(8.,penalty(x/5)+penalty(y/5)+.1*(penalty(x)+penalty(y)))+.15*v*v
                if k==n-1:
                    scores[i,j] += min(50.,(50 if local else 2)*(x*x+y*y))
                for h in range(len(q)-1,0,-1):
                    q[h]=q[h-1]
                q[0]=v
    return scores, int(counts.sum())

def batches(plant,rng,local,count=3):
    """For each state and mode signal, pair a free delay with mode-linked ages."""
    bounds=BOUNDS[plant.name]
    modes,ages,states=[],[],[]
    for i in range(count):
        m=make_signal(FAMILIES[i%3] if not local else FAMILIES[rng.integers(3)],plant,rng)
        d=make_delay_trace("mixed",plant.N,*bounds,rng)
        joint=np.where(m==rng.integers(1,3),*bounds)
        if local:
            if i%3==0:
                d[:]=bounds[0]
                joint[:]=bounds[1]
                if rng.random()<.3:
                    m[:]=m[0]
            elif i%3==1:
                d[::2],d[1::2]=bounds
                joint[:]=sum(bounds)-d
                if rng.random()<.3:
                    m[:]=m[0]
        x=plant.sample_ic(rng)
        if local:
            width=(.1,.45) if plant.name=='cstr' else (.55,1.65)
            x=plant.x_star+rng.uniform(*width,2)*rng.choice([-1,1],2)*plant.band
        modes.extend((m,m))
        ages.extend((d,joint))
        states.extend((x,x))
    modes=np.stack(modes)
    from unknown_scenarios import STATE_LIMITS
    return (modes,np.stack(ages),np.stack(states),np.array(list(plant.mode_params.values())),
            plant.name=="cstr",plant.x_star,plant.x_scale,plant.band,np.array(STATE_LIMITS[plant.name]))

def paired_change(cost, weight=.2):
    # The incumbent is row zero. The weight is lambda in the paired criterion.
    diff = (cost-cost[:1]).reshape(len(cost),-1,2)
    return (1-weight)*diff.mean(axis=(1,2))+weight*diff.max(axis=2).mean(axis=1)

def search_settings(name):
    """Initial means and standard deviations of the two search stages."""
    if name=="cstr":
        mean=np.array([-4.1,-4.25,-1.95,0,0,0,.5,-1.5,-1,1,.3,0,0,0,0,0])
        spread=np.array([.3,.3,.22,.6,.6,.3,.45,.65,.55,.35,.45,.225,.325,.275,.175,.225])
    else:
        mean=np.r_[.85,-.45,-2,np.zeros(13)]
        spread=np.r_[.3,.16,.5,.15,.08,.25,np.full(5,.25),np.full(5,.125)]
    return mean,spread

def fit(name,seed,iterations=(20,27),draws=14,drop=(),weight=.2,start=None):
    """Two-stage search. Coefficients listed in drop stay at zero."""
    plant=make_plant(name)
    mean0,width=search_settings(name) if start is None else start
    keep=np.ones(16,bool)
    keep[list(drop)]=False
    rng=np.random.default_rng(528800+seed)
    theta=np.zeros(16)
    steps=0
    curve=[]
    for local in (True,False):
        active=np.arange(16)[LOCAL if local else NONLINEAR]
        active=active[keep[active]]
        mean,spread=mean0[active],width[active]
        cov=np.diag(spread**2)
        if local and name=="cstr":
            cov[0,1]=cov[1,0]=.90*spread[0]*spread[1]
        check=batches(plant,np.random.default_rng(VAL+int(local)),local,24 if local else 60)
        if not local:
            rng=np.random.default_rng(217511+seed)
        for g in range(iterations[0 if local else 1]):
            pop=np.tile(theta,(draws+2,1))
            pop[1,active]=mean
            pop[2:,active]=rng.multivariate_normal(mean,cov,size=draws)
            raw,used=scores(pop,*batches(plant,rng,local),30 if local else 52,local)
            steps+=used
            rank=np.argsort(paired_change(raw,weight))
            elite=pop[rank[:5]][:,active]
            mean=.15*mean+.85*elite.mean(axis=0)
            cov=.3*cov+.7*np.cov(elite.T)+(.0003*np.diag(spread**2) if local else .003*np.eye(len(mean)))
            if (g+1)%(5 if local else 3)==0:
                choices=np.stack([theta,pop[rank[0]],theta,pop[rank[1]],pop[rank[2]]])
                choices[2,active]=mean
                loss,validation_used=scores(choices,*check,72 if local else 60,local)
                risk=paired_change(loss,weight)
                best=int(np.argmin(risk))
                theta=choices[best].copy()
                mean=.85*mean+.15*theta[active]
                curve.append(dict(local=local,generation=g+1,training_steps=steps,
                                  validation_scores=risk.tolist(),selected=best,weights=theta.tolist(),validation_steps=validation_used,
                                  group_means=loss[best].reshape(-1,2).mean(axis=0).tolist()))
    return theta,steps,curve

def train(name,seed):
    theta,steps,curve=fit(name,seed)
    assert steps<=196608
    (RESULTS/f"{name}_{seed}.json").write_text(json.dumps(dict(plant=name,seed=seed,steps=steps,
                                               weights=theta.tolist(),curve=curve),indent=2))
    print(name,seed,steps,curve[3]["group_means"],curve[-1]["group_means"],flush=True)

def benchmark_cases(plant,seed):
    from revision_rollouts import standard_scenarios
    bounds=BOUNDS[plant.name]
    start=TEST+2*seed
    general=list(standard_scenarios(plant,bounds,start,5))
    joint=[replace(case,ages=np.where(case.modes==m,*bounds),delay_pattern=f"short_in_mode_{m}")
           for case in standard_scenarios(plant,bounds,start+1,5)
           if case.delay_pattern=="iid" for m in (1,2)]
    return {"main":general,"joint":joint}

def policy(plant, seed, method):
    from stable_baselines3 import SAC,PPO,DDPG
    bounds=BOUNDS[plant.name]
    if method==METHODS[-1]:
        data=json.loads((RESULTS/f"{plant.name}_{seed}.json").read_text())
        return Feedback(np.asarray(data["weights"]),bounds[1])
    if method==METHODS[-2]:
        return Predictor(plant,bounds)
    path=(Path(plant_models.__file__).resolve().parent / "delay_aware_results" / "checkpoints"
          / plant.name / f"seed_{seed}" / f"{method.lower()}.zip")
    meta=json.loads(path.with_suffix(".json").read_text())
    assert meta["controller"]==method and meta["seed"]==seed and meta["plant"]==plant.name
    assert meta["budget"]==196608 and meta["delay_bounds"]==list(bounds)
    assert hashlib.sha256(path.read_bytes()).hexdigest().lower()==meta["checkpoint_sha256"].lower()
    return dict(SAC=SAC,PPO=PPO,DDPG=DDPG)[method].load(path,device="cpu")

def verify(plant, actor):
    """Local closed-loop matrix for each mode and age, checked by central differences."""
    from delay_aware_checks import sampled_blocks
    from mode_history import ModeHistoryEnv
    bounds=BOUNDS[plant.name]
    env=ModeHistoryEnv(plant,*bounds,"raw")
    width=plant.n+bounds[1]
    matrices={}
    rng=np.random.default_rng(595455)
    for m,d in product((1,2),bounds):
        x=plant.nominal_ic
        u=plant.u_star+.35*plant.u_span
        sim=advance(*x,u,np.asarray(plant.mode_params[m]),plant.name=="cstr")
        np.testing.assert_allclose(sim,plant.flow(x,u,m),atol=1e-11,rtol=0.)
        a,b=sampled_blocks(plant,m)
        def evaluate(z,history):
            obs=env.observe(z,m,history,d,dtype=np.float64)
            return actor.predict(obs[None,:])[0][0,0]
        z=rng.uniform(-.4,.4,width)
        for h in ((1,)*5,(2,)*5,(1,2,1,2,2)):   # the preceding labels do not enter
            assert evaluate(np.zeros(width),h)==0.
            np.testing.assert_allclose(evaluate(z,h),action(actor.w,*z[:2],z[2:],d,2*m-3))
        G=actor.w[:3]+(2*m-3)*actor.w[3:6]
        gain=np.r_[G[:2],G[2]*pooled_command(np.eye(bounds[1]),d,bounds[0])]
        epsilon=1e-6
        difference=np.array([(evaluate(r,(1,)*5)-evaluate(-r,(1,)*5))/(2*epsilon) for r in epsilon*np.eye(width)])
        np.testing.assert_allclose(gain,difference,atol=1e-8,rtol=0)
        L=np.zeros((width,width))
        L[:2,:2],L[:2,1+d],L[2],L[3:,2:-1]=a,b,gain,np.eye(width-3)
        matrices[m,d]=L
    env.close()
    return matrices

def evaluate():
    from revision_rollouts import rollout_many,episode_row
    from mode_history_study import write_csv
    from delay_aware_study import trajectory_rows
    from ppo_study import write_json
    import torch
    torch.set_num_threads(1)
    rows,series,checks=[],[],[]
    for name in BOUNDS:
        plant=CheckedCSTR() if name=="cstr" else make_plant(name)
        for seed in SEEDS:
            groups=benchmark_cases(plant,seed)
            figure=[replace(c,initial_state=plant.nominal_ic.copy()) for c in groups["main"]
                    if c.delay_pattern=="bursts" and c.case==0]
            for method in METHODS:
                controller=policy(plant,seed,method)
                if method==METHODS[-1]:
                    from delay_margin import certify
                    matrices=verify(plant,controller)
                    checks.append(certify(plant,seed,matrices))
                for cohort,cases in groups.items():
                    runs=rollout_many(controller,plant,BOUNDS[name],"raw",cases)
                    for run,c in zip(runs,cases,strict=True):
                        r=episode_row(run,plant,c)
                        settled=r["settling"] is not None and r["settling"]<=plant.horizon-10*plant.dt+1e-8
                        digest=hashlib.sha256(c.initial_state.tobytes()+c.modes.tobytes()+c.ages.tobytes()).hexdigest()
                        rows.append(dict(plant=name,controller=method,seed=seed,cohort=cohort,scenario=digest,
                                         settled=settled,mean_cost=r["cost"]/plant.N,**r))
                if seed==1:
                    runs=rollout_many(controller,plant,BOUNDS[name],"raw",figure)
                    series.extend(trajectory_rows(plant,method,figure,runs))
                print(name,seed,method,flush=True)
    summary=[]
    for name,group,family in product(BOUNDS,("main","joint"),("all",*FAMILIES)):
        expected=None
        for method in METHODS:
            trials=[r for r in rows if r["plant"]==name and r["controller"]==method and r["cohort"]==group
                    and family in ("all",r["mode_family"])]
            keys=[(r["seed"],r["scenario"]) for r in trials]
            if expected is None:
                expected=keys
            assert keys==expected and len(set(keys))==len(keys)
            times=[r["settling"] for r in trials if r["settled"]]
            item=dict(plant=name,cohort=group,family=family,controller=method,runs=len(trials),settled=len(times),
                      violations=sum(r["failed"] for r in trials),mean_cost=np.mean([r["mean_cost"] for r in trials]),
                      median_settling=np.median(times) if times else None)
            summary.append(item)
            if family=="all":
                print(item)
    assert len(rows)==2700
    write_csv(RESULTS/"episodes.csv",rows)
    write_csv(RESULTS/"comparison.csv",summary)
    write_csv(RESULTS/"trajectories.csv",series)
    write_json(RESULTS/"stability.json",checks)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["train","evaluate","run","baselines"])
    args=parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.task=="baselines":
        import torch
        from delay_aware_study import train_controller, ROOT
        torch.set_num_threads(1)
        for name,seed,method in product(BOUNDS,SEEDS,METHODS[:3]):
            train_controller(ROOT,name,seed,method,196608)
    if args.task in ("run","train"):
        for name,seed in product(BOUNDS,SEEDS):
            train(name,seed)
    if args.task in ("run","evaluate"):
        evaluate()
