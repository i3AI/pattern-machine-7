from run import *
from pm7.integrated.r529.scale import unit
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
def pooled(x):
    x=x.reshape(32,5,*x.shape[1:])
    return [a.mean((0,1)) for a in [x,x[:8],x[8:24],x[24:],x[8:]]]
for k,r in enumerate(rows):
    x,Q=world(k);p,paths,axes=network(x,k)
    check(Q.T@Q,np.eye(4))
    if not k:
        alt=x[:128].copy();alt[100:]*=-1
        check(network(alt,k)[0][:25],p[:25])
    for (z,h,out),v,step in zip(paths,axes,[1,4,4,1,4]):
        check(.5+(x[::step]*v[:,None,None,:]).sum(-1),z)
        check(np.array([a[0] for a in unit(z,1,1,k,0)]),h)
        check(out,(h-.5)[...,None]*v[:,None,None,:])
    check(axes[0][::4],axes[2])
    for e in r['samples']:
        t=e['t'];j=t//4;assert t%4==3 and t%24<23
        for i,step in [(0,1),(1,4)]:
            a=x[:t+1:step]
            g=np.hstack([a[1:].reshape(-1,4).T@np.roll(a[:-1],(u,v),(1,2)).reshape(-1,4) for u in range(-1,2) for v in range(-1,2)])
            check(abs(np.linalg.svd(g)[0][:,0]@axes[i][t//step]),1)
        for i,s in [(3,t),(4,t-3)]:
            a=x[:s+1].reshape(-1,4);check(abs(np.linalg.svd(a.T@a)[0][:,i-3]@axes[i][j if i==4 else t]),1)
        check(e['x'],pack(x[[t-3,t,t+1]])+.5);check(e['out'],pack(p[j])+.5)
        check(e['cost'],((p[j]-x[t+1])**2).mean((1,2,3)))
        for i,b in enumerate([t,j,j,t,j]):
            check(e['axes'][i],axes[i][b]);check(e['input'][i],paths[i][0][b]);check(e['sent'][i],paths[i][1][b])
    loss=[];parts=[];alignment=[]
    for t in range(3,len(x)-1,4):
        if t%24==23:continue
        j=t//4
        f,s,a,b,c=[z[2][m] for z,m in zip(paths,[t,j,j,t,j])]
        def correct(u,v,w):return u+.5*(v-u)@np.outer(w,w)
        check(p[j],[correct(f,s,axes[1][j]),f,s,correct(f,a,axes[2][j]),correct(b,c,axes[4][j]),correct(f,s[:,np.arange(14)-3],axes[1][j]),0*f])
        err=p[j]-x[t+1];loss.append(np.mean(err**2,(1,2,3)));parts.append(np.mean((err@Q)**2,(1,2)))
        alignment.append(abs(np.stack([axes[i][t if i in [0,3] else j] for i in [0,1,3,4]])@Q))
    check(r['values'],loss);check(r['cost'],pooled(np.array(loss)))
    check(r['components'],pooled(np.array(parts)));check(r['alignment'],pooled(np.array(alignment)))
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([532,2]).integers(0,12,(50000,12))
for key in ['cost','alignment','components']:check(np.mean([r[key] for r in rows],0),s[key])
c=np.array([r['cost'] for r in rows])
for i,j in np.ndindex(5,7):
    a=c[:,i,j];v=100*(a-c[:,i,0])/a
    check(s['effects'][i][j],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
print('verified projections, cross-clock timing, learners, examples, controls, splits and paired estimates')


