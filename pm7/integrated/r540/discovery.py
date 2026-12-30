import numpy as np
from pm7.integrated.r538.bridge import bridge
def observe(y,b,a):
    def estimate(j,h,n):
        total=np.zeros((n,28,28));count=np.zeros(n)
        for i in j:
            total[b[i]]+=a[i]*(y[4*i+h]-y[4*i]);count[b[i]]+=1
        return (total/np.maximum(count[:,None,None],1)).reshape(n,-1)
    return estimate(range(192),1,16),estimate(range(192),3,16),estimate(range(192,240),1,8)
def residual(A,v):
    diff=v-bridge(A,A,v[None])[0]
    return diff@diff/(v@v+1e-12)
def discover(X,Y):
    costs=np.array([[residual(np.delete(X,i,axis=0),y),residual(np.delete(Y,i,axis=0),x)] for i,(x,y) in enumerate(zip(X,Y))])
    return costs[:,0]<costs[:,1],costs
def chain(X,Y,Q,first):
    if not first.any() or first.all():return np.zeros_like(Q),np.zeros_like(Q)
    mid=bridge(X[first],Y[first],Q)
    return bridge(X[~first],Y[~first],mid),mid
def fit(X,Y,Q,k):
    first,cost=discover(X,Y)
    random=np.random.default_rng([540,k,8]).permutation(first)
    displaced=discover(np.roll(X.reshape(16,28,28),7,axis=2).reshape(16,-1),Y)[0]
    middle=bridge(X,Y,Q)
    roles=np.stack([first,random,displaced])
    routes=[chain(X,Y,Q,f) for f in roles]
    routes.insert(1,(bridge(X,Y,middle),middle))
    return routes,roles,cost
