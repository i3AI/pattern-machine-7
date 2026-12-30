from run import *
from copy import deepcopy
R=load(466)
assert [r['seed'] for r in R]==list(range(43200,43220))
for z,r,v in zip(R,load(463),load(465)):
    seed=z['seed'];ch,g=prefix(r,v)
    a,b=Store(ch),Store(ch)
    moments=[[g.r.xx.copy(),g.r.xy[:,0].copy(),g.r.n] for _ in range(3)]
    x,y,w,L,T=world(seed)
    ex={e['i']:e for e in z['examples']};events=[]
    for i,(X,Y,W) in enumerate(zip(x,y,w)):
        H=np.linalg.lstsq(np.vstack([X[:32],np.sqrt(.032)*np.eye(8)]),np.vstack([Y[:32],np.zeros((8,8))]),rcond=None)[0]
        u=X[32:34];t=Y[32:34];Q=X[34:]
        def predict(m):
            return Q@(m+u.T@np.linalg.solve(u@u.T+2*np.eye(2),t-u@m))
        p0=predict(a.zero);p=[]
        for j,ws in enumerate([a.stored(),b.stored(),[fit(a.life)]]):
            options=H@np.stack([a.zero,*ws])
            idx=np.linalg.norm(u@options-t,axis=(1,2)).argmin()
            saved=z['choices'][i];assert idx==saved[0][j]
            proposal=options[idx];d=predict(proposal)-p0
            s=(u@proposal).ravel();t0=t.ravel();l=np.linalg.norm(s);m=np.linalg.norm(t0)
            f=np.array([1,s@t0/max(l*m,1e-12),np.sum((s-t0)**2)/(l*l+m*m),min(l,m)/max(l,m)])
            xx,xy,n=moments[j];weight=np.clip(f@np.linalg.solve(xx+.001*n*np.eye(4),xy),0,1)
            assert np.isclose(weight,saved[1][j])
            p.append(p0+weight*d)
            moments[j]=[xx+np.outer(f,f)*(d[0]@d[0]),xy+f*(d[0]@(Y[34]-p0[0])),n+8]
        full=np.stack([p[0],p[1],p0,p[2],predict(H@W)])
        assert np.allclose(((full[:,1:]-Y[35:])**2).mean((1,2)),z['dev'][i])
        if i in ex:
            assert np.array_equal(ex[i]['x'],X) and np.array_equal(ex[i]['y'],Y)
            assert np.allclose(ex[i]['pred'],full) and np.allclose(ex[i]['h'],H)
        H=correct(x[i:i+1,:32],y[i:i+1,:32],.032,0)[0]
        if a.add(X[34]@H,Y[34]) is not None:events.append(i)
    saved=a.stored();assert np.allclose(saved,z['saved'])
    prevmean=ch.hist[-1];history=[[],[]]
    for i,Y in enumerate(L):
        target=Y[32::2].mean(0);chosen=[]
        for j,unit in enumerate([a,b]):
            ws=[unit.zero,*unit.stored(),unit.recent]
            keys=[0,*map(id,ws[1:-1]),-1]
            def cost(key):
                return sum(r[key] for r in history[j]) if key==0 or (len(history[j])==2 and all(key in r for r in history[j])) else np.inf
            k=np.argmin([cost(q) for q in keys])
            choices=prevmean@np.stack(ws)
            chosen.append(choices[k])
            if j==0:
                assert z['old'][i]==(k>0 and k<len(ws)-1 and any(ws[k] is q for q in saved))
                assert np.isclose(z['oracle'][i],((choices[:-1]-target)**2).mean(1).min())
            loss=((choices-Y[:32].mean(0))**2).sum(1)
            history[j]=(history[j]+[dict(zip(keys,loss))])[-2:]
        pred=np.stack([*chosen,prevmean@a.recent,prevmean@fit(a.life),prevmean@T[i]])
        assert np.allclose(((pred-target)**2).mean(1),z['levels'][i])
        if i+256 in ex:
            e=ex[i+256];assert np.array_equal(prevmean,e['x']) and np.array_equal(target,e['target']) and np.allclose(pred,e['pred'])
        nxt=Y[:32].mean(0)
        if a.add(prevmean,nxt) is not None:events.append(i+256)
        b.add(prevmean,nxt);prevmean=nxt
    assert events==[u[0] for u in z['events']]
    for key,val in score(np.array(z['dev']),np.array(z['levels']),z['old']).items():assert np.array_equal(val,z[key])
    print(seed,*[np.where(~np.array(z[key]))[0].tolist() for key in ('devices','back','keep')],len(events))
for k in ('devices','back','keep','passes','acquired','retained'):print(k,np.sum([z[k] for z in R],0))
for i,n in [(0,32),(96,32),(128,64),(192,32),(224,32)]:
    d=np.array([z['dev'][i:i+n] for z in R]);print(i,d.mean((0,1)).round(4),d.mean(1).std(0)[0].round(4),'first',d[:,0].mean(0).round(4))
for i in [0,48,96]:
    for s,t in [(0,1),(0,3),(3,8),(32,48)]:
        d=np.array([z['levels'][i+s:i+t] for z in R]);print(i,s,t,d.mean((0,1)).round(4),d.mean(1).std(0)[0].round(4))
print('oracle',np.mean([z['oracle'][3:8] for z in R]),'old',np.sum([z['old'][3:8] for z in R]))
