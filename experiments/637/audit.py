import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.637.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];stream=m.source(k);A,F,order=next(stream)
    samples={v['t']:v for v in r['samples']}
    scores=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    tr=np.array(r['trace']);goals=np.random.default_rng([637,1,k])
    M=np.zeros((12,12));D=M.copy();prev=None
    from pm7.integrated.r633.bank import Bank
    lo=Bank(12,9,1);sig=Bank(12,5,5)
    streams=[[] for _ in range(4)];maps=np.zeros((4,6,8,12));ns=[0]*4;last=[-1]*4
    ad=np.zeros((6,8,12));active=0;size=1;layout=np.zeros((4,8,12))
    def mix(w):
        b=np.arange(12)<lo.size
        return .15*b/lo.size+.85*(w/w.sum() if w.sum() else b/lo.size)
    def rows(j):
        a=maps[j,:ns[j]]
        return a/(.001+a.sum(2,keepdims=True))
    def add(j,i):
        s=streams[j];s.append((c,i))
        if len(s)>=8 and len(s)%4==0:
            x,y=np.array(s[-8:]).T
            err=np.square(rows(j)[:,x]-np.eye(12)[y]).sum((1,2))/8
            if ns[j]<6 and (ns[j]==0 or min(err)>.35):
                last[j]=ns[j];ns[j]+=1
            else:last[j]=int((err+.15*(np.arange(ns[j])!=last[j])).argmin())
            maps[j,last[j]]+=np.eye(8)[x].T@np.eye(12)[y]
    for t,(rule,age,c,d,a,b) in enumerate(stream):
        assert d==order[rule,c] and (rule<2 if t<1792 else rule>=2 if t<3328 else c<6)
        if t:assert age==(tr[t-1,1]+1 if rule==tr[t-1,0] else 0)
        if t>=3328:
            x,y=np.array(streams[1][-8:]).T;V=np.concatenate([rows(1),rows(3)])
            best=np.square(V[:,x]-np.eye(12)[y]).sum((1,2)).argmin()
            P=np.array([[mix(w[h]) for h in [6,7]] for w in [ad[active],maps[0,last[0]],maps[1,last[1]],V[best],maps[2,last[2]],layout.sum(0),layout[rule]]])
            out=(P@lo.W[:,:,0]@a[0].T).reshape(7,2,14,14)
            z=(a[0]@A.T)[:,4].reshape(14,14)
            goal=goals.integers(2)
            Y=np.stack([m.old.roll(z,m.old.moves[l]) for l in order[rule,6:]])
            choice=np.square(out-Y[goal]).sum((2,3)).argmin(1)
            eq(scores[t-3328,0],np.square(out-Y).mean((1,2,3)))
            # Equal forecasts can differ by a final floating point operation.
            if not np.array_equal(scores[t-3328,1],choice!=goal):
                out=(P@(a[0]@lo.W)[:,:,0]).reshape(7,2,14,14)
                choice=np.square(out-Y[goal]).sum((2,3)).argmin(1)
                eq(scores[t-3328,1],choice!=goal)
            if t in samples:
                for name,val in dict(p=P,pred=out,x=z,y=Y,goal=goal).items():eq(samples[t][name],val)
        if a is not None:i=lo.learn(*a)
        if b is not None:j=sig.learn(*b)
        if a is not None and b is not None:
            M[i,j]+=1
            if prev is not None:D[prev,j]+=1
            prev=i
        if a is not None:
            for l in [0,1,2]:add(l,i)
        else:
            if D[:,j].sum():add(2,D[:,j].argmax())
            if M[:,j].sum()==0:continue
            i=M[:,j].argmax();add(0,i);add(3,i)
        layout[rule,c,i]+=1
        w=ad[active,c]
        if w.sum() and w.argmax()!=i:
            cnt=ad[:size,c].sum(1);sup=ad[:size,c,i]/cnt.clip(min=1)
            if sup.max()>0:active=sup.argmax()
            elif size<6:active=size;size+=1
            else:active=cnt.argmin()
        ad[active,c,i]+=1
        assert tr[t,6]==active and tr[t,7]==last[0]
    eq(M,r['pairs'])
    for i,ix in enumerate(m.groups(tr)):
        for h in range(2):eq(scores[ix,h].mean(0),r['cost'][5*h+i])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([637,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i%10,j]-a[:,i%10,[0,1,3][i//10]]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

