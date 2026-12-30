from run import *
rows=json.loads((here/'results.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
for k,r in enumerate(rows):
    x,times,edges=world(k)
    for t in times:x[t+1:t+128]=np.nan
    W=np.stack([np.linalg.lstsq(np.vstack([x[i:i+64],np.eye(8)]),np.vstack([x[i+1:i+65],np.zeros((8,8))]),rcond=None)[0] for i in range(0,512,64)])
    X=list(np.eye(9));Y=list(np.zeros((9,72)))
    start=512;loss=np.ones(8);track=np.ones(2)
    masked=run_stream(x,times)
    for i,(b,c) in enumerate(zip(r['probes'],masked,strict=True)):
        t=times[i];assert t==b['t']
        check(c['out'],b['out'])
        for u in range(start,t):
            loss=(15*loss+((x[u]@W-x[u+1])**2).mean(1))/16
        current=(loss+1e-8)**-8;current/=current.sum()
        phase=sum(t>=edges)
        assert b['phase']==(phase if t+144<=edges[phase] else -1)
        reg=np.linalg.lstsq(X,Y,rcond=None)[0]
        f=np.r_[1,current*8]
        def norm(v):
            a=(v@reg[:,:8]).clip(min=0)
            return a/a.sum() if a.sum() else np.full(8,.125)
        base=np.mean(Y[9:],axis=0)[:8]/8 if i else np.ones(8)/8
        weights=np.stack([norm(f),current,np.ones(8)/8,base,norm(X[-1] if i else np.eye(9)[0])])
        start=t+128
        fast=x[start]@W
        pred=weights@fast
        trust=(track+1e-8)**-4
        trust=trust[0]/trust.sum()
        out=np.vstack([pred,(f@reg[:,8:]).reshape(8,8)@x[start],trust*pred[0]+(1-trust)*base@fast])
        err=np.mean((out-x[start+1])**2,1)
        track=(track*7+err[[0,3]])/8
        a=x[start:start+16];d=x[start+1:start+17]
        z=(((a@W-d)**2).mean((1,2))+1e-8)**-8
        z/=z.sum()
        mat=sum(np.outer(v,u) for u,v in zip(a,d))/16
        for key,val in [('teacher',z),('mat',mat),('before',x[t]),('weights',weights),('x',a[0]),('fast',fast),('target',d[0]),('out',out),('cost',err),('trust',trust)]:check(val,b[key])
        X.append(f);Y.append(np.r_[z*8,mat.ravel()])
stats=json.loads((here/'estimates.json').read_text())
idx=np.random.default_rng([502,2]).integers(0,24,(50000,24))
def report(d):return [d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()]
for z,cut in zip(stats,[slice(-32,None),slice(8)]):
    temp=[[[b['cost']+[b['trust']] for b in r['probes'] if b['phase']==j][cut] for j in range(3)] for r in rows]
    c=np.array(temp).mean(2)
    v=np.concatenate([c,(c[:,0:1]+c[:,2:3])/2],1)
    check(v.mean(0),z['cost'])
    g=100*(v[:,:,:7]-v[:,:,:1])/v[:,:,:7]
    for j in range(4):
        for h in range(1,7):check(report(g[:,j,h]),z['effects'][j][h])
        check(report(100*(v[:,j,3]-v[:,j,6])/v[:,j,3]),z['trust'][j])
    check(report(g[:,3,3]-g[:,1,3]),z['contrast'])
print('verified every probe with hidden frames removed and augmented least squares, direct forecasts, training pairs, phases and paired intervals')
