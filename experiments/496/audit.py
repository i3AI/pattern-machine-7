from run import *
from pm7.integrated.r493.reciprocal import System
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10)
obs,a=stream()
assert (np.isfinite(obs).sum(2)==6).all()
close(obs[:5121,:24],obs[:5121,24:])
close(a[:,:24],a[:,24:])
rows=json.loads((here/'results.json').read_text())
m=Trust(48); ref=System(2)
sel=[1,25];hist=[];err=[];ws=[]
loss=np.ones((2,48))
samples={e['t']:j for j,e in enumerate(rows[0]['samples'])}
for t in range(N):
    w=(loss[0]+1e-8)**4
    w=w/(w+(loss[1]+1e-8)**4)
    B=m.s.B
    if t==10001:
        import copy
        alt=copy.deepcopy(m)
        check=alt.tick(obs[t],a[t],-obs[t+1])
    if t%2048==0 and t:
        x,y=map(np.array,zip(*hist))
        for k in range(2):
            xx=x[:,k];yy=y[:,k]
            close(np.linalg.solve(np.eye(81)+xx.T@xx,xx.T@yy),m.R[sel[k]].T)
    out,e,weight=m.tick(obs[t],a[t],obs[t+1])
    if t==10001:close(check[0],out)
    f=ref.tick(obs[t,sel],a[t,sel],obs[t+1,sel])[0][2:4]
    close(f,out[0,sel])
    hist.append((m.X[sel,t%64],m.Y[sel,t%64]))
    if len(hist)>256:hist.pop(0)
    close(w,weight)
    old=ws[t-512] if t>=512 else np.full(48,.5)
    ws.append(w)
    close(out[2:],np.stack([(1-u[:,None])*out[0]+u[:,None]*out[1] for u in [np.full(48,.5),w,old]]))
    cost=np.nansum((out-obs[t+1])**2,axis=2)/6
    loss=(63*loss+cost[:2])/64
    if t>=4096:err.append(cost.T)
    if t in samples:
        for k,r in enumerate(rows):
            z=r['samples'][samples[t]]
            for key,val in [('pred',out[:,k]),('x',obs[t,k]),('a',a[t,k]),('y',obs[t+1,k]),('err',cost[:,k]),('w',w[k])]:
                close(np.array(z[key],float),val)
cost=np.array(err).transpose(1,0,2).reshape(48,16,4,256,5).mean(3)
close(cost,[r['cost'] for r in rows])
close(np.array(ws[4096:]).T.reshape(48,16,4,256).mean(3),[r['weight'] for r in rows])
assert [r['win'] for r in rows]==(cost.mean((1,2))[:,3]<cost.mean((1,2))[:,2]).tolist()
data=json.loads((here/'estimates.json').read_text())
idx=np.random.default_rng([496,2]).integers(0,24,(50000,24))
c=cost.mean((1,2)).reshape(2,24,5)
for i in range(5):
    d=(c[:,:,i]-c[:,:,3])*100/c[:,:,i]
    for j,v in enumerate([*d,d[1]-d[0]]):
        close(data['all']['all']['effects'][j][i][:3],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5])])
print('checked all costs, weights, samples, primary intervals, changed suffix and two original r493 streams with recent refits')

