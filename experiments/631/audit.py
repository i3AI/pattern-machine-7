from pathlib import Path
import importlib,sys,json
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
mod=importlib.import_module('experiments.631.run')
from pm7.integrated.r631.adapt import *
here=mod.here
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def test_grad():
    r=np.random.default_rng(631)
    X,Y,Q,T=[r.normal(size=d) for d in [(31,9),31,(31,9),31]]
    w=r.normal(size=45)
    def fn(v):
        b=v[:9];B=v[9:].reshape(9,4);f,z,state=fit(X,Y,b,B);e=Q@f-T
        g,H=grad(Q.T@e/31,b,B,z,state)
        return .5*np.mean(e**2),np.r_[g,H.ravel()]
    delta=1e-5
    a=np.array([(fn(w+d)[0]-fn(w-d)[0])/(2*delta) for d in delta*np.eye(45)])
    eq(a,fn(w)[1])
def infer(X,y,b,B):
    n=len(B.T)
    z=np.linalg.lstsq(np.vstack([X@B,np.sqrt(.002*len(y))*np.eye(n)]),np.r_[y-X@b,np.zeros(n)],rcond=None)[0]
    return b+B@z,z
def audit(k,r,loss):
    gen=mod.source(k);A,B,P=next(gen)
    eq(A.T@A,np.eye(9));eq(B.T@B,np.eye(4));eq(P.T@P,np.eye(4))
    u=Learner(B,P);idx=np.indices((14,14)).reshape(2,-1)
    def get(x):
        i,j=idx
        return np.stack([x[(i-a)%14,(j-b)%14] for a in (-1,0,1) for b in (-1,0,1)],1)@A
    for t,(ids,a,b,y,z,wrong,ds) in enumerate(gen):
        assert ids[0]!=ids[1]
        for i in ids:assert (mod.meta['labels'][k][i]>=5)==(768<=t<1152)
        if 896<=t<1024:assert set(b.ravel())=={0,1}
        else:eq(np.sort(b.ravel()),np.sort(mod.images[k,ids[1]].ravel())/255)
        eq(np.sort(a.ravel()),np.sort(mod.images[k,ids[0]].ravel())/255)
        assert len(ds)==1+int(1024<=t<1152)
        X=get(a);Q=get(b)
        eq(y.ravel(),np.mean([X@A.T[:,mod.moves.index(d)+(mod.moves.index(d)>=4)] for d in ds],axis=0))
        eq(z,np.mean([np.roll(b,d,(0,1)) for d in ds],axis=0))
        if t==768:snapshot=(u.b.w.copy(),u.B.w.copy())
        if t>=768:
            for v,w in zip(snapshot,u.snapshot):eq(v,w)
        pred,codes,ops=u.issue(X,y.ravel(),Q,wrong.ravel())
        if t%37==0 or t in [767,768,896,1024,1152] or t in [s['t'] for s in r['samples']]:
            for i,(label,base,D) in enumerate([(y,u.b.w,u.B.w),(wrong,u.b.w,u.B.w),(y,*getattr(u,'snapshot',(u.b.w,u.B.w))),(y,u.random.w,B)]):
                w,h=infer(X,label.ravel(),base,D)
                eq(w,ops[i]);eq(codes[i],h);eq(Q@w,pred[i])
            eq(infer(X,y.ravel(),np.zeros(9),np.eye(9))[0],ops[-1]);eq(Q@ops[-1],pred[7]);eq(Q@u.local.w,pred[4])
            eq(codes[4],P.T@(y.ravel()-X@u.add[0][0].w))
            for i,(base,D) in enumerate(u.add):eq(pred[5+i],Q@base.w+D.w@codes[4 if not i else 0])
        distances=np.array([np.square(np.roll(a,h,(0,1))-y).sum() for h in mod.moves])
        i=np.argmin(distances/196);eq(distances[i],distances.min());d=mod.moves[i]
        allp=np.vstack([pred,b.ravel(),np.roll(b,d,(0,1)).ravel()])
        eq(loss[t],((allp-z.ravel())**2).mean(1))
        for s in r['samples']:
            if s['t']==t:
                for name,v in dict(ids=ids,a=a,b=b,y=y,target=z,wrong=wrong,moves=ds,pred=allp.reshape(-1,14,14),code=codes,filters=ops@A.T).items():eq(s[name],v)
        u.update(z.ravel())
    groups=loss[640:].reshape(5,128,10)
    eq(r['cost'],np.vstack([groups.mean(1),groups[1:,:16].mean(1)]))
    for j,s in enumerate(r['samples'][1::2]):assert s['t']==640+j*128+(groups[j,:,0]-groups[j,:,7]).argmax()
if __name__=='__main__':
    test_grad()
    rows=json.load(open(here/'results.json'));scores=np.load(here/'scores.npy')
    with ProcessPoolExecutor(3) as pool:list(pool.map(audit,range(12),rows,scores))
    a=np.array([v['cost'] for v in rows])
    eq([r['win'] for r in rows],a[:,:5,0]<a[:,:5,3])
    idx=np.random.default_rng([631,2]).choice(12,(50000,12))
    for i,s in enumerate(json.load(open(here/'estimates.json'))):
        d=a[:,i]-a[:,i,0:1]
        eq(s,np.stack([d.mean(0),*np.quantile(d[idx].mean(1),[.025,.975],axis=0),(d>0).sum(0),d.min(0),d.argmin(0)],1))
    print('631 finite difference, chronology, ridge fits, all predictions, statistics and samples verified')
