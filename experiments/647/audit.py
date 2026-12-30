import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.647.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    g,refs,R,X,Y,I,law,ph,M=m.source(k)
    live=np.random.default_rng([647,k,1]).integers(2,size=4096);live[1536:]=k%2
    rng=np.random.default_rng([647,k,2]);u=m.Recognize(refs)
    samples={s['t']:s for s in r['samples']}
    full=k in [0,1]
    for t,a in enumerate(live):
        J=I[a,t];d=1-a;label=law[t,g[a,refs[a]]]
        if t>=1536 and t%4==0:
            ix=(t-1536)//4
            start=rng.normal(size=(2,4,4));start/=np.linalg.norm(start,axis=2,keepdims=True)
            xx=rng.normal(size=(256,4));obs=np.einsum('bi,cbi->cb',xx,np.einsum('cij,ijk->cik',start,R[a])[:,g[a]])+.1*rng.normal(size=(2,256))
            q=rng.normal(size=(256,4)) if d==0 else rng.choice([-1.,1.],(256,4))
            w=rng.normal(size=256)/16;goal=rng.normal()
            answer=[]
            for h in range(1,9):
                Jm=M[law[t+h],np.arange(4)]
                start=np.einsum('cij,ijk->cik',start,Jm)
                change=rng.random(4)<.04;z=rng.normal(size=(4,4));z/=np.linalg.norm(z,axis=1,keepdims=True)
                start[:,change]=z[change]
                if h in (1,8):
                    answer.append((np.einsum('bi,cbi->cb',q,np.einsum('cij,ijk->cik',start,R[d])[:,g[d]])+.1*rng.normal(size=256))@w)
            answer=np.array(answer);loss=(answer-goal)**2
            eq(Z[ix,0,:,7],loss[:,0]-loss.min(1))
            eq(Z[ix,1],Z[ix,0]>0)
            assert np.all(np.isclose(Z[ix,0],0)|np.isclose(Z[ix,0],np.ptp(loss,axis=1)[:,None]))
            if t in samples:
                s=samples[t]
                for key,value in dict(x=xx,y=obs,q=q,weights=w,goal=goal,target=answer).items():eq(s[key],value)
                pred=np.array(s['pred']);choice=np.argmin((pred-goal)**2,2)
                eq(s['decision'],choice);eq(s['regret'],Z[ix,0])
                eq(np.take_along_axis(loss,choice,axis=1)-loss.min(1,keepdims=True),Z[ix,0])
                eq(((pred-answer[:,None])**2).mean(2),Z[ix,2])
                if full:
                    st=u.issue(a,X[a,t],J,Y[a,t,J],label)
                    F=u.mem[a].predictors(u.F[a],label)
                    L=u.ties[a].routing()[0]
                    _,i,ok=u.ties[d].routing()
                    for j in range(2):
                        est=np.stack([np.linalg.solve(xx[l].T@xx[l]+.002*l.sum()*np.eye(4),xx[l].T@obs[j,l]) for l in L])
                        eq(est,s['states'][j])
                        for n,h in enumerate([1,8]):
                            for b in [0,1,2,3,4,5,7,8]:
                                if b==8:msg=est.ravel()@u.maps[a,d,h].W
                                else:
                                    z=st[n+1,0] if b==7 else np.einsum('bi,bij->bj',est,F[b,n]).ravel()
                                    msg=z@u.translate[d][0].W
                                eq((w*ok)@np.sum(q*msg.reshape(32,4)[i],1),pred[n,b,j])
        if full:u.update(a,X[a,t],Y[a,t],label)
    for j,ix in enumerate([np.ones(640,bool),*((ph[1536:4096:4]==h).any(1) for h in (1,2))]):
        assert ix.sum()==r['count'][j]
        for l in range(3):
            for h in range(2):eq(Z[ix,l,h].mean(0),r['cost'][6*l+3*h+j])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([647,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

