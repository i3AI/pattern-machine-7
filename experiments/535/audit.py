from run import *
from pm7.integrated.r529.scale import network as base,pool
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    y=world(k);ex={e['t']:e for e in r['samples']}
    if k==0:
        alt=y[:192].copy();alt[97:]=1-alt[97:]
        for (t,a),(_,b) in zip(network(y,k),network(alt,k)):
            if t>96:break
            for v,u in zip(a,b):check(v[0],u[0])
    ref=dict(base(y[:192],k));history=[[] for i in range(3)]
    values=[]
    for t,levels in network(y,k):
        losses=[]
        for i,(h,(p,u,w)) in enumerate(zip([1,3,7],levels)):
            check(p[5],y[t]);a=p[4];d=28//len(u)
            b=a.reshape(len(u),d,len(u),d).mean((1,3))
            if t in ref:
                if i:check(ref[t][i][0][0],u)
                check(ref[t][i][0][4],b if i else a)
            def expand(v):return np.kron(v-b,np.ones((d,d)))
            X=np.stack([y[t]-a,expand(u),expand(u[:,np.arange(len(u))-3])],2)
            check((a+.5*X[:,:,1]).clip(0,1),p[3])
            if t in ex or t in (4,8,12):
                past=[m for time,m in history[i] if time<=t]
                G=sum(.9**j*m for j,m in enumerate(reversed(past))) if past else np.zeros((4,4))
                for cols,v in zip(([0,1],[0],[0,2]),w):
                    check(np.clip(np.linalg.lstsq(G[np.ix_(cols,cols)]+.001*np.eye(len(cols)),G[cols,3],rcond=None)[0],0,1),v)
            for m,(cols,v) in enumerate(zip(([0,1],[0],[0,2]),w)):
                check(p[m],(a+(X[:,:,cols]*v).sum(2)).clip(0,1))
            Z=np.concatenate([X,(y[t+h]-a)[...,None]],2)
            history[i].append((t+h,np.einsum('ijk,ijl->kl',Z,Z)/784))
            loss=((p-y[t+h])**2).mean((1,2));losses.append(loss)
            if t in ex:
                e=ex[t]['levels'][i];check(ex[t]['x'],y[t-3:t+1])
                for name,data in dict(out=p,upper=u,target=y[t+h],cost=loss).items():check(e[name],data)
                for a,v in zip(e['weights'],w):check(a,v)
        if t%24 in [4,8,12,16]:values.append(losses)
    check(values,r['values'])
    a=np.array(values).reshape(3,2,8,4,3,6)[:,::1-2*(k%2)]
    q=[*a[:,0],*a[:,1],a[1:,0],a[1:,1],a[1:,0,0],a[1:,1,0]]
    check(np.concatenate([u.reshape(-1,3,6).mean(0) for u in q]),r['cost'])
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([535,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]);check(c.mean(0),s['cost'])
for i,j in np.ndindex(30,6):
    a=c[:,i,j];v=100*(a-c[:,i,0])/a
    check(s['effects'][i][j],[v.mean(),*np.percentile(v[idx].mean(1),[2.5,97.5]),sum(v>0),min(v),v.argmin()])
print('verified prefix, r529 anchors, delayed regression weights, outputs, examples, splits and intervals')

