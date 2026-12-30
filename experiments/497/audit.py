from run import *
obs,a=stream()
def check(x,y):np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-10)
check(obs[:12289,:24],obs[:12289,24:48]);check(a[:,:24],a[:,48:])
assert (np.isfinite(obs).sum(2)==6).all()
rows=json.loads((here/'results.json').read_text())
m=Trust(72)
past=[];features=[];targets=[];loss=np.ones((2,1,48))
cost=[];weights=[]
for t in range(end):
    B=m.s.B[:48]
    raw=m.tick(obs[t],a[t],obs[t+1])[0]
    f=m.X[:,t%64].copy()
    features.append(f);targets.append(m.Y[:,t%64].copy())
    if past:
        P=np.stack(past)
        local=P[:,:48]
        donor=np.tile(P[:,48:],(1,2,1,1))
        hidden=np.stack([np.matmul(v,f[:48,:,None])[...,0] for v in [local,donor]])
        sc=np.matmul(B,hidden[...,None])[...,0]
        pred=np.concatenate([np.tile(raw[3,:48],(2,1,1,1)),sc],1)
    else:pred=np.tile(raw[3,:48],(2,1,1,1))
    if t>=12288:
        eligible=t//1024-2
        values=pred[:,:eligible+1]
        z=-8*np.log(loss[:,:eligible+1]+1e-8)
        w=np.exp(z-z.max(1,keepdims=True))
        w/=w.sum(1,keepdims=True)
        local,foreign=np.einsum('dbn,dbni->dni',w,values)
        out=np.array([raw[0,:48],raw[1,:48],raw[3,:48],values[0].mean(0),foreign,local])
        cost.append(np.nansum((out-obs[t+1,:48])**2,2).T/6)
        i=(t-12288)//1024
        weights.append(w[0,5+2*i:7+2*i].sum(0))
        if t%1024 in (0,127,511,1023):
            j=4*i+[0,127,511,1023].index(t%1024)
            sample=[r['samples'][j] for r in rows]
            for key,v in [('pred',out.transpose(1,0,2)),('x',obs[t,:48]),('a',a[t,:48]),('y',obs[t+1,:48]),('err',cost[-1]),('bank',pred.transpose(2,0,1,3))]:
                check(np.array([s[key] for s in sample],float),v)
            actual=np.array([s['w'] for s in sample])
            check(actual[:,:,:eligible+1],w.transpose(2,0,1))
            assert not actual[:,:,eligible+1:].any()
    loss=(63*loss+np.nansum((pred-obs[t+1,:48])**2,3)/6)/64
    if t%1024==1023:
        X=np.stack(features,1);Y=np.stack(targets,1)
        past.append(np.linalg.solve(np.eye(81)+X.swapaxes(1,2)@X,X.swapaxes(1,2)@Y).swapaxes(1,2))
        features.clear();targets.clear()
        loss=np.concatenate([loss,loss[:,:1]],1)
c=np.array(cost).transpose(1,0,2).reshape(48,4,8,128,6).mean(3)
check(c,[r['cost'] for r in rows])
check(np.array(weights).T.reshape(48,4,8,128).mean(3),[r['weight'] for r in rows])
idx=np.random.default_rng([497,2]).integers(0,24,(50000,24))
for block,z in zip([slice(4),slice(1),slice(4,8),slice(8)],json.loads((here/'estimates.json').read_text())):
    v=c[:,:,block].mean((1,2)).reshape(2,24,6)
    check(v.mean(1),z['cost'])
    for j in range(6):
        d=100*(v[:,:,j]-v[:,:,5])/v[:,:,j]
        for k,q in enumerate([*d,d[0]-d[1]]):
            check(z['effects'][k][j][:5],[q.mean(),*np.percentile(q[idx].mean(1),[2.5,97.5]),(q>0).sum(),q.min()])
            if j!=5:assert q.argmin()==z['effects'][k][j][5]
print('verified direct fits, age exclusions, prior errors, examples, all costs, weights, contrasts and intervals')
