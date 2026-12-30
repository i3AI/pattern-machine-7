import numpy as np,json
from pathlib import Path
def code(a):return np.unique(a,axis=0,return_inverse=True)[1]
def solve(seed,track):
    if track:
        n=24;idx=np.arange(n);scene=np.where(idx==0,1,np.where(idx==seed,2,0))
        nxt=np.tile(((idx+1)%n)[:,None],(1,6));p=.5*(scene[nxt]==np.arange(6)//2)
    else:
        n=32;idx=np.arange(n);words=np.random.default_rng(seed).choice(32,2,replace=False)
        nxt=(2*idx[:,None]+np.arange(2))%32;b=.5+.4*np.isin(idx,words)
        p=np.stack([1-b,b],1)
    A=np.zeros((n,n));np.add.at(A,(idx[:,None],nxt),p)
    pi=np.linalg.lstsq(np.vstack([A.T-np.eye(n),np.ones(n)]),np.r_[np.zeros(n),1],rcond=None)[0]
    assert np.allclose(pi@A,pi) and (pi>0).all()
    f=A@A@A@p
    one=code(p);grp=one.copy();sizes=[]
    def refine(g):return code(np.column_stack([g,np.where(p>0,g[nxt],-1)]))
    while True:
        sizes.append(len(set(grp)));h=refine(grp)
        if len(set(h))==sizes[-1]:break
        grp=h
    bad=np.array([len(set(refine(one)[one==v]))>1 for v in one])
    if track:
        state=idx;w=pi;path=(idx[:,None]+np.arange(-14,1))%n
        raw=scene[path];recent=one[path[:,-8:]]
    else:
        num=np.arange(2**15);raw=(num[:,None]>>np.arange(14,-1,-1))&1
        path=(num[:,None]>>np.arange(10,-1,-1))%32;state=path[:,-1]
        w=pi[path[:,0]]*p[path[:,:-1],raw[:,5:]].prod(1);recent=one[path[:,-8:]]
    assert abs(w.sum()-1)<1e-10 and np.allclose(np.bincount(state,weights=w),pi)
    pred={};stats={}
    for name,j in dict(full=state,refined=grp[state],one=one[state],eight=code(recent),now=code(raw[:,-1:]),short=code(raw[:,-8:]),long=code(raw)).items():
        total=np.bincount(j,weights=w)
        a=np.stack([np.bincount(j,weights=w*v) for v in f[state].T],1)/total[:,None]
        q=a[j];pred[name]=q
        loss=-(w[:,None]*f[state]*np.log2(q.clip(1e-100))).sum()
        stats[name]=dict(loss=loss,cases=len(total))
    assert np.max(abs(pred['refined']-f[state]))<1e-10
    for z in stats.values():z['excess']=z['loss']-stats['full']['loss']
    gap=np.abs(pred['eight']-f[state]).sum(1)
    select=[np.where(state==v)[0][np.argmax(gap[state==v])] for v in idx]
    ex=[dict(state=int(state[j]),raw=raw[j].tolist(),recent=recent[j].tolist(),group=int(grp[state[j]]),forecasts={k:q[j].round(7).tolist() for k,q in pred.items()}) for j in select]
    return dict(seed=seed,world='track' if track else 'word',words=[] if track else words.tolist(),sizes=sizes,conflict=pi[bad].sum(),stats=stats,examples=ex,focus=int(state[gap.argmax()]))
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([solve(i,False) for i in range(1760,1780)]+[solve(i,True) for i in [4,6,8,10]]))
