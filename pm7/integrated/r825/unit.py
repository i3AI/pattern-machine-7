from pm7.integrated.r824.unit import *
def transfer(U,t,T,pick,reward,train,k):
    P,A=attention(U,t,T,pick,reward,train,k)
    j=np.arange(len(U))
    l=P[:,4].argmax(1)
    h=np.random.default_rng([825,k,1]).integers(2,size=len(U))
    best=U.copy()
    best[j,l,h]=T[j,l,h]
    return np.concatenate([P,classify(*train,product(best)).transpose(0,2,1)],1),np.column_stack([A,2*l+h])
