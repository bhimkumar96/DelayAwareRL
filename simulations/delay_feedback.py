"""Process equations and training trials shared by the delay-aware controller."""
from pathlib import Path
import math
import numpy as np
from numba import njit
from plant_models import make_signal
from variable_delay_environment import make_delay_trace

BASE = Path(__file__).resolve().parent
BOUNDS = {"cstr": (2,3), "bio": (7,8)}
SEEDS = (1,2,3)
FAMILIES = ("periodic", "adt", "arbitrary")
VAL, TEST = 574615, 682791


@njit
def rhs(a,b,u,p,cstr):
    if cstr:
        rate = math.exp(25.-8750./max(250.,b))*a
        return p[0]/100*(p[1]-a)-rate, p[0]/100*(p[2]-b)+50000/239*rate+50000/23900*(u-b)
    s = max(0.,b)
    rate = .53*s/(.12+s+.4545*s*s)
    return (rate-u)*a, u*(p[0]-b)-rate*a/p[1]


@njit
def penalty(t):
    return math.sqrt(1+t*t)-1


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

