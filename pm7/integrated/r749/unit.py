import numpy as np
from pm7.integrated.r748.unit import posterior,init
def responses(X):
    X=X-X.mean(1,keepdims=True)
    return X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
def group(R,k):
    N=len(R);A=(R@R.T)**2;np.fill_diagonal(A,0)
    i,j=np.triu_indices(N,1);r=np.random.default_rng([749,k,1])
    values=[]
    for _ in range(32):
        B=np.zeros_like(A);B[i,j]=r.permutation(A[i,j])
        values.append(np.linalg.eigvalsh(B+B.T)[-2])
    cutoff=np.median(values);d,V=np.linalg.eigh(A)
    n=max(1,(d>cutoff).sum());X=V[:,-n:]
    X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
    C=[X[0]]
    def dist():return ((X[:,None]-np.array(C))**2).sum(-1)
    for _ in range(n-1):C.append(X[dist().min(1).argmax()])
    for _ in range(20):
        tag=dist().argmin(1)
        C=[X[tag==i].mean(0) if (tag==i).any() else c for i,c in enumerate(C)]
    return tag,cutoff,d
def kernel(B,C):
    g=B.T@B
    return g/max(1e-12,np.sum(g*C))
def mix(models):
    w=np.array([v for b,v in models]);w=np.exp(w-w.max());w/=w.sum()
    return w@np.stack([b for b,v in models]),w
def infer(initial,B,U,R,groups,shuffled,ids,x,y,fam):
    mu,O,F,C=initial
    base=[posterior(K,x,y) for K in [F,O]]
    def solve(b):return posterior(kernel(b,C),x,y)
    def grouped(g):return [solve(B[g==j]) for j in np.unique(g)]
    tags=grouped(ids)
    similar=R@responses((base[0][0]@U.T)[None])[0]
    choices=[grouped(groups),[solve(B)],grouped(shuffled),[solve(B[-12:])],[solve(B*similar[:,None])],tags,[tags[fam]],[]]
    return [mix(base+other) for other in choices]

