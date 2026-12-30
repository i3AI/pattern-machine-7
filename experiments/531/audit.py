from run import *
from pm7.integrated.r529.scale import unit
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,q=world(k);p,d,z,h=predict(x,k);y=pack(x)+.5
    assert np.all(np.isfinite(p)) and p.min()>=0 and p.max()<=1
    check(np.linalg.norm(d,axis=2),1);check(d[:,1],np.full_like(d[:,1],.5))
    check(np.diff(d[:,2],axis=0),0);check(np.diff(d[191:,5],axis=0),0)
    check(p[:192,0],p[:192,6]);check(p[:192,0],p[:192,5]);check(p[:,8],.5)
    check(z,np.sum(x[:,None]*d[:,:,None,None],axis=-1)+.5)
    if k==0:
        alt=x[:192].copy();alt[60:]*=-1
        check(predict(alt,k)[0][:60],p[:60])
    for j in range(7):
        for start in (range(0,768,192) if j==6 else [0]):
            length=192 if j==6 else 768
            for i,(v,idx,B) in enumerate(unit(z[start:start+length,j],1,1,k,0)):
                check(v,h[i+start,j])
    for e in r['samples']:
        t=e['t']
        for name,a in dict(prev=y[t-1],x=y[t],input=z[t],sent=h[t],axes=d[t],out=p[t],target=y[t+1],cost=r['loss'][t]).items():check(e[name],a)
        a=x[:t+1].reshape(-1,4)
        U=np.linalg.svd(a.T@a)[0]
        check(abs(U[:,0]@d[t,3]),1);check(abs(U[:,3]@d[t,4]),1)
        for j,start,end in [(0,0,t),(5,0,min(t,191)),(6,t//192*192,t)]:
            m=x[start+1:end+1].reshape(-1,4)
            g=np.hstack([m.T@np.roll(x[start:end],(a,b),(1,2)).reshape(-1,4) for a in range(-1,2) for b in range(-1,2)])
            check(abs(np.linalg.svd(g)[0][:,0]@d[t,j]),1)
        for j in range(7):
            a=p[t,j].reshape(14,2,14,2).transpose(0,2,1,3).reshape(14,14,4)
            check(a-.5,(h[t,j]-.5)[...,None]*d[t,j])
    costs=np.square(p[:-1]-y[1:,None]).mean((-1,-2));check(costs,r['loss'])
    def left(a):return np.sign(((a[...,:14]-.5)**2).sum((-1,-2))-((a[...,14:]-.5)**2).sum((-1,-2)))
    acc=(1+left(p[:-1])*left(y[1:,None]))/2;check(acc,r['correct'])
    for key,data in [('cost',costs),('accuracy',acc),('alignment',abs(d@q)[:-1])]:
        a=data[np.arange(768).reshape(4,8,24)[:,:,1:23]]
        check([b.mean((0,1)) for b in [*a,*a[:,:1],a[2:].reshape(16,22,-1),a[2+k%2],a[3-k%2],a[2:,0]]],r[key])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([531,2]).integers(0,12,(50000,12))
for key in ['cost','alignment','accuracy']:check(np.mean([r[key] for r in rows],0),s[key])
c=np.array([r['cost'] for r in rows])
for i,j in np.ndindex(12,9):
    a=c[:,i,j];v=100*(a-c[:,i,0])/a
    check(s['effects'][i][j],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
print('verified projections, delay, learners, examples, controls, splits and paired estimates')

