from run import *
from pm7.integrated.r529.scale import unit,patches
from pm7.integrated.r531.channel import directions
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
old=json.loads((here.parent/'532/results.json').read_text())
for k,r in enumerate(rows):
    x,Q=world(k);p,paths,slow,prior,read=network(x,k)
    if k==0:
        alt=x[:128].copy();alt[100:]*=-1
        check(network(alt,k)[0][:25],p[:25])
    check(slow[0],x[::4])
    a=np.array(list(directions(x,k)))[:,3]
    for s,w in [(1,paths[0][2]),(3,a)]:
        check([v@(np.eye(4)-np.outer(b,b)) for v,b in zip(x[::4],w[::4])],slow[s])
    check(slow[2][0],x[0]);check(slow[2][1:],x[4::4]-p[:-1,4])
    def msg(i):
        z,h,w=paths[i]
        return (h-.5)[...,None]*w[:,None,None,:]
    check(prior[:4],0)
    for j in range(4):check(prior[4+j::4],msg(2)[:-1])
    for i,y in enumerate([x,*slow,x-prior]):
        z,h,w=paths[i]
        check(z,np.clip(.5+(y*w[:,None,None,:]).sum(3),0,1))
        t=len(y)-1
        g=np.hstack([y[1:].reshape(-1,4).T@np.roll(y[:-1],(u,v),(1,2)).reshape(-1,4) for u in range(-1,2) for v in range(-1,2)])
        check(abs(np.linalg.svd(g)[0][:,0]@w[t]),1)
    check(p[:,4],msg(0)[3::4]);check(p[:,6],msg(5)[3::4]);check(p[:,8],0)
    for j,i in enumerate([2,3,4,1,None,2]):
        if i==None:continue
        f=p[:,6 if j==5 else 4]
        check(p[:,j],f+.5*np.array([a@np.outer(b,b) for a,b in zip(msg(i)-f,paths[i][2])]))
    for t,(_,_,B) in enumerate(unit(paths[5][0],1,1,k,0)):
        if t%4!=3:continue
        w=paths[5][2][t];j=t//4
        pair=(.5+x[t-1:t+1]@w).clip(0,1);check(read[j][0],pair)
        a,b=patches(pair)
        err=((a@B.T-pair[1].reshape(-1,1))**2).reshape(14,14,-1)
        best=sum(np.roll(err,(u,v),(0,1)) for u in range(-3,4) for v in range(-3,4)).round(11).argmin(2)
        out=(b*B[best.ravel()]).sum(1).reshape(14,14).clip(0,1)
        check(p[j,7],(out-.5)[...,None]*w)
    for e in r['samples']:
        t=e['t'];j=t//4
        check(e['x'],pack(x[[t-3,t,t+1]])+.5);check(e['out'],pack(p[j])+.5)
        check(e['cost'],((p[j]-x[t+1])**2).mean((1,2,3)))
        check(e['prior'],pack(prior[t])[0]+.5);check(e['probe'],[*read[j][0],read[j][1]])
        for i,b in enumerate([t,j,j,j,j,t]):
            check(e['axes'][i],paths[i][2][b]);check(e['input'][i],paths[i][0][b]);check(e['sent'][i],paths[i][1][b])
    err=np.array([p[t//4]-x[t+1] for t in range(3,767,4) if t%24<23])
    cost=(err**2).mean((2,3,4));check(r['values'],cost)
    check(cost[:,[3,4,8]],np.array(old[k]['values'])[:,[0,1,6]])
    for key,y in [('cost',cost),('components',((err@Q)**2).mean((2,3)))]:
        check(r[key],[v.mean(0) for v in (y,y[:40],y[40:120],y[120:],y[40:])])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([533,2]).integers(0,12,(50000,12))
for key in ['cost','components']:check(np.mean([r[key] for r in rows],0),s[key])
c=np.array([r['cost'] for r in rows])
for i,m,j in np.ndindex(5,6,9):
    a=c[:,i,j];v=100*(a-c[:,i,[0,1,2,5,6,7][m]])/a
    check(s['effects'][i][m][j],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
print('verified causal residuals, 532 anchors, learned directions, readout probe, predictions, splits and intervals')

