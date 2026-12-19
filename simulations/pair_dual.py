"""Dual obstruction to pairwise quadratic synthesis in the CSTR.
A failure here is specific to the stated quadratic controller/metric family.
"""
from pathlib import Path
import numpy as np
from itertools import product, combinations
from fractions import Fraction as F
import json
from design import sampled, positive

PATH = Path(__file__).with_name("pair_dual.json")


def raw_edges(depth, method):
    blocks=sampled('cstr',method)
    nodes=list(product((1,2),repeat=depth))
    for i,word in enumerate(nodes):
        for m,d in product((1,2),(2,3)):
            j=nodes.index(((m,)+word)[:depth])
            A=np.zeros((5,5),dtype=object)
            A[:2,[0,1,1+d]]=blocks[m]
            A[3:,2:-1]=np.eye(2,dtype=int)
            yield i,j,A


def edges(depth, method):
    all_edges = list(raw_edges(depth, method))
    for i in range(2**depth):
        for pair in combinations(all_edges[4*i:4*i+4], 2):
            yield from pair


def solve(depth):
    import cvxpy as cp
    n=2**depth
    S=[np.zeros((5,5)) for _ in range(n)]
    U=[np.zeros(5) for _ in range(6*n)]
    t=cp.Variable()
    Z=[]
    constraints=[]
    for k,(i,j,A) in enumerate(edges(depth,"zoh")):
        Q=cp.Variable((10,10),symmetric=True)
        Z.append(Q)
        constraints.append(Q >> t*np.eye(10))
        H=Q[5:,:5]
        U[k//2]=U[k//2]+H[2,:]
        W=A.astype(float).T@H
        S[i]=S[i]+Q[:5,:5]+W+W.T
        S[j]=S[j]+Q[5:,5:]
    constraints.extend([u==0 for u in U])
    constraints.extend([-s >> t*np.eye(5) for s in S])
    constraints.append(sum(cp.trace(q) for q in Z)==1)
    problem=cp.Problem(cp.Maximize(t),constraints)
    problem.solve(solver='CLARABEL',tol_gap_abs=1e-10,tol_feas=1e-10,max_threads=1)
    print(depth,problem.status,t.value)
    return np.array([q.value for q in Z])


def verify(Z,depth,method):
    S=[np.zeros((5,5),dtype=object) for _ in range(2**depth)]
    U=[np.zeros(5,dtype=object) for _ in range(6*len(S))]
    for k,(i,j,A) in enumerate(edges(depth,method)):
        Q=np.vectorize(F.from_float,otypes=[object])(Z[k])
        H=Q[5:,:5]
        if k%2==1:
            H[2,:]=-U[k//2]
            Q[:5,7]=H[2,:]
        U[k//2]+=H[2,:]
        W=A.T@H
        S[i]+=Q[:5,:5]+W+W.T
        S[j]+=Q[5:,5:]
        positive(Q)
        assert sum(x*x for x in H.flat)<1
    assert all(not any(u) for u in U)
    for s in S:
        print('margin',depth,method,np.linalg.eigvalsh(-s.astype(float)).min())
        positive(-s-F('1e-10')*np.eye(5,dtype=int))


if __name__=="__main__":
    import sys
    build='--synthesize' in sys.argv
    data={} if build else json.loads(PATH.read_text())
    for d in (0,1):
        if build:
            data[str(d)]=solve(d).tolist()
        for m in ['zoh','rk4']:
            verify(np.array(data[str(d)]),d,m)
    if build:
        PATH.write_text(json.dumps(data,indent=2))
