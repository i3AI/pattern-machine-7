from run import *
from pm7.integrated.r524.spatial import patches
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
rows=json.loads((here/'results.json').read_text())
assert len(set(np.ravel(meta['indices'])))==12*56
for k,r in enumerate(rows):
    y,visits=world(k);check(np.array(meta['labels'][k])>=5,(np.arange(56)>=24)&(np.arange(56)<40))
    assert len({tuple(v[0][-2:]) for v in visits[:8]})==8
    for j,v in enumerate(visits):
        assert len({tuple(u[-2:]) for u in v})==len(v)
        for s in (0,7,23):
            frame=np.zeros((28,28))
            for idx,a,b,i,l in v:
                ids=np.ix_((np.arange(14)+a+s*i)%28,(np.arange(14)+b+s*l)%28)
                frame[ids]=np.maximum(frame[ids],images[k,idx]/255)
            check(frame,y[j*24+s])
    p,W,ids=predict(y);X=patches(y);Y=y.reshape(len(y),-1)
    if k==0:
        alt=y.copy();alt[194:]=0;check(predict(alt)[0][:194],p[:194])
    for t in list(range(0,192,24))+[192,203,411]:
        w=np.linalg.lstsq(np.vstack([X[t],np.eye(9)]),np.r_[Y[t+1],np.zeros(9)],rcond=None)[0]
        check(w,W[t])
    for m,c in zip(masks(),r['cost']):check(((p[m]-Y[1:][m,None])**2).mean((0,2)),c)
    for e in r['samples']:
        t=e['t'];a=max(0,t-33);M=W[a:t-1]
        for key,val in [('prev',y[t-1]),('x',y[t]),('target',y[t+1]),('out',p[t]),('maps',M),('current',W[t-1]),('slots',ids[t]),('cost',((p[t]-Y[t+1])**2).mean(1))]:check(e[key],val)
        check(p[t,2],np.clip(X[t]@W[t-1],0,1));check(p[t,3],Y[t])
        for j,maps in [(0,M),(4,np.eye(9)),(5,W[max(a,t//192*192):t-1])]:
            if len(maps)==0:check(p[t,j],Y[t]);continue
            err=((X[t-1]@maps.T-Y[t,:,None])**2).reshape(28,28,-1)
            cost=sum(np.roll(err,(u,v),axis=(0,1)) for u in range(-3,4) for v in range(-3,4)).reshape(784,-1)
            pred=np.clip(X[t]@maps.T,0,1)
            chosen=np.array(e['slots'])-a if j==0 else cost.round(11).argmin(1)
            check(cost[np.arange(784),chosen],cost.min(1))
            if j==0:
                check(pred[np.arange(784),chosen],p[t,j])
                check(pred[:,err.sum((0,1)).round(11).argmin()],p[t,1])
            else:
                ok=(cost-cost.min(1,keepdims=True)<1e-9)&(abs(pred-p[t,j,:,None])<1e-8)
                assert ok.any(1).all()
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([524,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]);check(s['cost'],c.mean(0))
for i,j in np.ndindex(11,6):
    v=c[:,i,j];a=v-c[:,i,0]
    for key in ['absolute','effects']:
        if key=='effects' and min(v)==0:assert s[key][i][j] is None;continue
        d=a if key=='absolute' else 100*a/v
        check(s[key][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified source split, positions, predictions, kernel choices, samples and paired estimates')
