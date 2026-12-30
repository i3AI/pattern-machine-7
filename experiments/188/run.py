from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'186/run.py'))
def cluster(d):return a['cluster'](d*(.25/.15))
def unit(P):
    i=np.arange(len(P));y=P[i,:,i];m=cluster(abs(y[:,None]-y[None,:]).max(-1))
    seed=m.copy();sizes=[m.max()+1]
    while True:
        y=P@np.eye(m.max()+1)[m]
        d=np.abs(y[:,None]-y[None,:]).sum(-1).max(-1)/2
        d[m[:,None]!=m[None,:]]=1
        m=cluster(d)
        if m.max()+1==sizes[-1]:return m,seed,sizes
        sizes.append(m.max()+1)
def same(m,x):return bool(np.array_equal(m[:,None]==m[None,:],x[:,None]==x[None,:]))
def dynamics(r):
    true,phys,states=a['a']['dynamics']();true[:,1]=true[:,0];true[:,0]=0
    d=np.array([min(abs(i-j),8-abs(i-j))-1 for i,j in states])
    p=r.permutation(np.repeat([.1,.9],14))[phys]
    for i,t in enumerate(states):
        j=states.index(t[::-1]);true[i,0,i]=p[i];true[i,0,j]=1-p[i]
        true[i,1,j]+=true[i,1,i];true[i,1,i]=0
    assert np.allclose(true.sum(-1),1)
    return true,phys,states,d
def run(seed):
    r=np.random.default_rng(seed);true,phys,states,d=dynamics(r)
    u=r.integers(2,size=131072);z=np.empty(len(u)+1,int);z[0]=r.integers(56)
    cdf=true.cumsum(2)
    for j,(b,h) in enumerate(zip(u,r.random(len(u)))):z[j+1]=cdf[z[j],b].searchsorted(h)
    P=a['trans'](z,u);once,start,s1=unit(P);Q=a['trans'](once[z],u);upper,_,s2=unit(Q);twice=upper[once]
    oe=unit(true)[0];H=np.eye(oe.max()+1)[oe]
    qe=np.einsum('ij,jab->iab',H.T/H.sum(0)[:,None],true@H);te=unit(qe)[0][oe]
    power=np.eye(56);pred=[];ret=[]
    for j in range(7):
        pred.append(power@np.eye(start.max()+1)[start]);ret.append(power.diagonal());power=power@P[:,1]
    y=np.stack(pred,1);direct=cluster(abs(y[:,None]-y[None,:]).sum(-1).max(-1)/2)
    y=np.stack(ret,1);back=cluster(abs(y[:,None]-y[None,:]).max(-1))
    support=np.concatenate([r.choice(np.unique(phys[d==k]),2,replace=False) for k in range(4)])
    out=dict(seed=seed,states=states[:7],models={},support=support,sizes=[s1,s2],correct=[same(once,phys),same(twice,d)],exact=[same(oe,phys),same(te,d)],persistence=P[np.arange(7),:,np.arange(7)],upper=Q[once[:7],:,once[:7]])
    return a['score'](out,true,phys,d,u,z,z,np.arange(56)[:,None],support,dict(raw=np.arange(56),once=once,twice=twice,direct=direct,back=back,distance=None))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(9000,9020)],default=lambda x:x.tolist(),allow_nan=False))
