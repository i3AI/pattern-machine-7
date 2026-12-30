"""A pair of local predictive compressors with optional partner errors."""
import numpy as np

class Unit:
    def __init__(self,x):
        self.x=x
        e,q=np.linalg.eigh(x.T@x+np.eye(x.shape[1]))
        self.W=(q/np.sqrt(e))@q.T
        self.z=x@self.W

    def fit(self,y,width=2,check=False):
        b=self.z.T@y
        q=np.linalg.eigh(b@b.T)[1][:,-width:]
        self.P=self.W@q*np.sqrt(len(y))
        self.code=self.x@self.P
        self.forecast=self.z@q@(q.T@b)
        if check:
            assert np.allclose(self.code.T@self.code+self.P.T@self.P,len(y)*np.eye(width))
            assert np.allclose(self.forecast,self.code@(self.code.T@y)/len(y))
        return self.forecast

def compress(x,test,y,local,rng,side,check=False):
    units=[Unit(a) for a in x]
    def output():
        return (np.column_stack([u.code for u in units]),
                np.column_stack([z@u.P for z,u in zip(test,units)]))
    result=[]
    for mode in ('cooperate','independent','shuffle','local'):
        predictions=[np.zeros_like(y),np.zeros_like(y)]
        order=[side,1-side]
        for k,j in enumerate(order*2 if mode in ('cooperate','shuffle') else order):
            value=y
            if mode=='local':value=local[j]
            elif mode in ('cooperate','shuffle') and k:
                other=predictions[1-j]
                if mode=='shuffle':other=other[rng.permutation(len(y))]
                value=y-other
            predictions[j]=units[j].fit(value,check=check)
        result.append(output())
    allx=np.column_stack([x[0],x[1][:,4:]])
    alltest=np.column_stack([test[0],test[1][:,4:]])
    global_unit=Unit(allx)
    global_unit.fit(y,4,check)
    result.extend([(global_unit.code,alltest@global_unit.P),(allx,alltest)])
    return result

def overlap(z):
    a,b=np.split(z-z.mean(0),2,axis=1)
    v=np.linalg.qr(a)[0].T@np.linalg.qr(b)[0]
    return np.sum(v*v)/2
