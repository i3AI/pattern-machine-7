import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.640.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    group,refs,rank,F,reset,W,X,Y=m.source(k);eq(group,r['group']);eq(refs,r['refs'])
    samples={v['t']:v for v in r['samples']}
    from pm7.integrated.r639.anchors import Ties,random_ties,sufficient,solve
    from pm7.integrated.r640.dynamics import message
    ties=Ties(256,refs);hist=[];diag=[]
    eq(np.linalg.norm(W,axis=2),1.)
    eq(((W[:-1,:,None,:]@F)[:,:,0])[~reset[1:]],W[1:][~reset[1:]])
    noise=Y-(X*W[:,group]).sum(2);assert abs(noise.std()-.1)<.001
    def reg(x,y,weights):
        wt=np.sqrt(weights/weights.sum())[:,None]
        return np.linalg.lstsq(np.vstack([x*wt,np.sqrt(.002)*np.eye(4)]),np.vstack([y*wt,np.zeros((4,y.shape[1]))]),rcond=None)[0]
    for t in range(2560):
        for h,lag in enumerate([1,8]):
            change=reset[t+1:t+lag+1].any(0)[group]
            assert Z[t,h,25]==change.sum() and Z[t,h,16]==256-change.sum()
        x=X[t];y=Y[t]
        L,i,ok=ties.routing();rm,ri,ro=random_ties(rank,L.sum(1))
        v=sufficient(x,y)
        z,mean=message(L,v)
        hist.append(np.vstack([z,mean,message(rm,v)[0],x*y[:,None],message(np.eye(4)[group].T,v)[0]]))
        if t>=1024:diag.append([ok.mean(),np.mean(group[refs[i[ok]]]==group[ok])])
        if t in samples:
            a=samples[t];j=a['j']
            for key,val in dict(x=x,y=y,z=z,index=i,ok=ok,links=L[i[j]],q=X[[t+1,t+8]],target=Y[[t+1,t+8]]).items():eq(a[key],val)
            pred=np.array(a['pred'])
            mask=L[i[j]]
            eq(z[i[j]],reg(x[mask],y[mask,None],np.ones(mask.sum()))[:,0])
            ids=[i[j],32+i[j],64+ri[j],96+j,352+group[j]]
            vals=np.array([v[ids] for v in hist])
            for h,lag in enumerate([1,8]):
                query=X[t+lag,j]
                for b in range(5):
                    transition=reg(vals[:-lag,b],vals[lag:,b],(191/192)**np.arange(t-lag,-1,-1))
                    future=vals[-1,b]@transition
                    if b==0:eq(future,a['upper'][h][i[j]])
                    eq(pred[h,b,j],future@query*[ok[j],ok[j],ro[j],True,True][b])
                eq(pred[h,5,j],z[i[j]]@query*ok[j]);eq(pred[h,6],0)
                law=W[t].copy()
                for _ in range(lag):law=.96*(law[:,None,:]@F)[:,0]
                eq(pred[h,7],(law[group]*X[t+lag]).sum(1))
                loss=(pred[h]-Y[t+lag])**2
                eq(loss.mean(1),Z[t,h,:8])
                changed=reset[t+1:t+lag+1].any(0)[group]
                eq(changed,a['changed'][h]);eq(loss[:,changed].sum(1),Z[t,h,17:25])
        ties.update(x,y)
    eq(np.mean(np.array(diag).reshape(3,512,2),1),r['diag'])
    eq(Z[:,:,:8]*256,Z[:,:,8:16]+Z[:,:,17:25])
    for h in range(2):
        for i in range(3):
            start=1024+512*i
            eq(Z[start:start+512,h,:8].mean(0),r['cost'][5*h+i])
        for j,p in enumerate([8,17]):
            a=Z[1536:2552,h].sum(0)
            eq(a[p:p+8]/a[p+8],r['cost'][5*h+3+j])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([640,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

