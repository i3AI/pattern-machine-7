import numpy as np
def solve(G,H):
    return np.linalg.solve(G+1.1*np.eye(len(G)),H)
def top(G):
    return .5*np.linalg.eigh((G+G.T)*.5)[1][:,-8:]
def projections(B,Y,m,rng):
    matrices=[];G=np.zeros((32,32));t=np.arange(len(B))
    for j in (0,1):
        ids=t[m[j]&(t%64>0)&(t%64<63)]
        U=B[ids];G+=U.T@U
        past=np.column_stack([Y[j,ids-1],Y[j,ids]]).reshape(-1,8,4).mean(2)
        for A in [past,Y[j,ids+1]]:
            H=A.T@U
            P=H.T@solve(A.T@A,H)
            matrices.append(P/np.trace(P)+.0001*np.eye(32))
    shared=top(np.linalg.inv(np.mean(np.linalg.inv(np.stack(matrices)),0)))
    random=.5*np.linalg.qr(rng.normal(size=(32,8)))[0]
    groups=np.repeat(np.eye(8),4,0)/4
    return [shared,top(G),random,groups,top(np.mean(matrices,0)),.5*np.eye(32)]
def fit(X,B,Y,a,b,W):
    # Each cross product uses a single endpoint's visits.
    F=X[a];U=B[a];V=B[b]
    T=solve(F.T@F,(F.T@U)@W)
    R=solve(W.T@(V.T@V)@W,W.T@(V.T@Y[b+1]))
    return T,R

