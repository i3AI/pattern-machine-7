"""Diagnose projections at fixed outgoing width with a common receiver."""
import numpy as np
from .hierarchy_v1 import Unit
from .phase_v1 import fit

def trace(x,y,cut,records):
    unit=Unit(x.shape[1],y.shape[1],4)
    blocks=[];samples={}
    for i in range(0,len(x)-63,64):
        a,_,g,p=unit.observe(x[i:i+64],y[i:i+64])
        if i+64==cut:fixed=unit.aligned.copy()
        blocks.append(np.column_stack([a,g]))
        for j in records:
            if i<=j<i+64:samples[j]=dict(x=x[j],y=y[j],p=p[j-i])
    z=np.vstack(blocks)
    return z[:,4:],z[:,:4],fixed,samples

def means(x,k,idx):
    s=np.vstack([np.zeros(x.shape[1]),np.cumsum(x,0)])
    return (s[idx+1]-s[idx+1-k])/k

def scale(x,n):
    mu=x[:n].mean(0);sd=np.maximum(x[:n].std(0),1e-6)
    return np.column_stack([np.ones(len(x)),(x-mu)/sd]),mu,sd

def evaluate(g,live,fixed,select,train,test,Y,seed,record):
    random=np.linalg.qr(np.random.default_rng(seed).normal(size=fixed.shape))[0]
    design,mu,sd=scale(means(g,8,select),len(select))
    teacher=fit(design,Y[select,:4])
    idx=np.r_[train,test];n=len(train)
    raw=[means(g,k,idx) for k in (8,64)]
    code=[[means(live,k,idx) for k in (8,64)],[v@fixed for v in raw],
          [v@random for v in raw],[teacher[0]+((v-mu)/sd)@teacher[1:] for v in raw],
          raw,[np.empty((len(idx),0))]]
    outs=[];weights=[];inputs=[]
    for a in code:
        x,_,_=scale(np.column_stack(a),n)
        w=fit(x[:n],Y[train])
        outs.append(x[n:]@w);weights.append(w);inputs.append(x[n:][np.searchsorted(test,record)])
    pred=np.stack(outs,1);err=((pred-Y[test,None])**2).reshape(len(test),len(code),2,4).mean(3)
    score=err.mean(0)
    def example(i,t):
        k=np.searchsorted(test,t)
        return dict(t=int(t),target=Y[t],pred=pred[k],inputs=[a[i] for a in inputs],
                    selectinput=np.r_[1,(raw[0][k+n]-mu)/sd],taught=code[3][0][n+k])
    return dict(score=score,loss=err,weights=weights,teacher=teacher,examples=[example(i,t) for i,t in enumerate(record)])
