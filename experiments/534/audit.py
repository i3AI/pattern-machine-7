from run import *
from pm7.integrated.r534.fields import tiles,pack,unit
from pm7.integrated.r533.residual import network as old
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    y=world(k);p,paths=network(y,k)
    assert y.min()>=.25 and y.max()<=.75 and np.all(y.std((1,2))>0)
    if not k:
        prev=old(tiles(y[:192]-.5),k)[0]
        check(pack(prev[:,0])+.5,p[:48,0]);check(pack(prev[:,4])+.5,p[:48,1])
        alt=y[:192].copy();alt[80:]=1-alt[80:]
        check(network(alt,k)[0][:20],p[:20])
    check(p[:48,0],p[:48,2]);check(paths[4][2],.5);check(y[3::4],p[:,5]);check(p[:,6],.5)
    check(np.array([f[0] for f in unit(y,1,1,k,0)])[3::4],p[:,4])
    for i,j in [(0,0),(2,2),(4,3)]:
        z,h,w=paths[i];b,s,v=paths[i+1]
        f=(h-.5)[...,None]*w[:,None,None]
        check((tiles(y[3::4]-.5)*w[:,None,None]).sum(3)+.5,z)
        if i==0:check(pack(f)+.5,p[:,1])
        corr=s-.5-(f*v[:,None,None]).sum(3)
        check(pack(f+.5*corr[...,None]*v[:,None,None])+.5,p[:,j])
    for e in r['samples']:
        t=e['t'];i=t//4;check(e['x'],y[[t-3,t-1,t,t+1]])
        check(e['out'],p[i]);check(e['cost'],((p[i]-y[t+1])**2).mean((1,2)))
        for a,name in enumerate(('input','sent','axes')):check(e[name],[u[a][i] for u in paths])
    a=[];b=[]
    for t in range(3,len(y)-1,4):
        if t%24==23:continue
        j=t//4;a.append(((p[j]-y[t+1])**2).mean((1,2)))
        X=np.stack([paths[0][2][j],paths[1][2][j]],1);Y=tiles(y[t+1]-.5).reshape(196,4).T
        b.append(((X@np.linalg.lstsq(X,Y,rcond=None)[0]-Y)**2).mean())
    check(a,r['values']);assert (np.array(b)<=np.array(a)[:,0]+1e-10).all()
    for key,u in [('cost',a),('floor',b)]:
        d=np.array(u).reshape(3,2,40,-1)[:,::1-2*(k%2)]
        q=[*d[:,0],*d[:,1],d[1:,0],d[1:,1],d[1:,0,:5],d[1:,1,:5]]
        check(np.array([v.reshape(-1,d.shape[-1]).mean(0) for v in q]).squeeze(),r[key])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([534,2]).integers(0,12,(50000,12))
for key in ['cost','floor']:check(np.mean([r[key] for r in rows],0),s[key])
c=np.array([r['cost'] for r in rows])
for i,j in np.ndindex(10,7):
    a=c[:,i,j];v=100*(a-c[:,i,0])/a
    check(s['effects'][i][j],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
print('verified 533 path, active fields, examples, projections, ceiling, scores and intervals')

