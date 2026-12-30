from run import *
def solve(x,y):
    return np.linalg.lstsq(np.vstack([x,np.eye(x.shape[1])]),np.vstack([y,np.zeros((x.shape[1],y.shape[1]))]),rcond=None)[0]
R=json.loads((here/'results.json').read_text())
S=json.loads((here.parent/'481/results.json').read_text())
assert [r['seed'] for r in R]==[s['seed'] for s in S]==list(range(43200,43220))
ceiling=[]
for q,r in zip(S,R):
    model={k:np.array(v) for k,v in q['model'].items()}
    m,out=prev.predict(model,np.array(q['h']),np.array(q['x']))
    assert np.allclose(m,q['messages']) and np.allclose(out,q['pred'])
    kind,(s,a,_),(t,b,real)=world(q)
    assert np.array_equal(kind,r['kind']) and sum(kind)==4
    assert np.allclose(b[:,:16],np.repeat(b[::4,:16],4,0))
    assert np.allclose(real[:,:16],np.repeat(real[::4,:16],4,0))
    assert np.allclose(np.linalg.norm(t[::4,16]-t[1::4,16],axis=1),3)
    g=model['ids'][1];ix=sorted(set(g),key=lambda k:(-sum(g==k),k))[:2]
    lower=np.stack([model['vec'][1,k] for k in ix])
    assert np.array_equal(lower,extract(q))
    proj=np.linalg.eigh(model['full'][-8:]@model['full'][-8:].T)[1][:,-2:][:,::-1]
    A=paths(q,s,a);B=paths(q,t,b)
    for state,Y in [(a,A),(b,B)]:
        assert np.allclose(Y[0].reshape(state.shape[:-1]+(2,)),state@lower.T)
        assert np.allclose(abs(Y[1].reshape(state.shape[:-1]+(2,))),abs(state@proj))
        assert np.array_equal(Y[3],state.mean(2)) and np.array_equal(Y[5],Y[0])
    y=np.stack([a[0,i+1:i+9].reshape(8,32) for i in range(16,528)])
    target=real[:,17:].reshape(512,8,32)
    preds=[];checks=[]
    for k,(X,Y) in enumerate(zip(A,B)):
        assert np.allclose(r['inputs'][k],Y[:12,8:17])
        h=np.column_stack([np.ones(512),np.stack([X[0,i-8:i].ravel() for i in range(16,528)])])
        cur=X[0,16:528]
        test=np.column_stack([np.ones(512),Y[:,8:16].reshape(512,-1)])
        if k>=5:
            preds.append((np.c_[test,Y[:,16]]@solve(np.c_[h,cur],y.reshape(512,-1))).reshape(512,8,32));checks.append(True);continue
        fut=np.stack([X[0,i+1:i+9].ravel() for i in range(16,528)])
        weight=solve(cur-cur.mean(0),fut-fut.mean(0))
        v=np.stack([np.linalg.eigh(w@w.T)[1][:,-1] for w in np.split(weight,8,axis=1)])
        ids=np.array(r['groups'][k])
        checks.append(np.array_equal(np.equal.outer(ids,ids),np.equal.outer(kind,kind)))
        forecasts=[];removed=[]
        for j in range(8):
            group={j}
            for _ in range(8):group|=set(np.flatnonzero((abs(v@v[list(group)].T)>=.8).any(1)))
            assert group==set(np.flatnonzero(ids==ids[j]))
            d=np.linalg.svd(v[list(group)],full_matrices=False)[2][0]
            d*=np.sign(d[np.argmax(abs(d))])
            assert np.allclose(Y[:12,16]@d,np.array(r['message'])[:,k,j])
            w=solve(np.c_[h,cur@d],y[:,j])
            removed.append(test@w[:-1]);forecasts.append(np.c_[test,Y[:,16]@d]@w)
        if k==0:cut=np.stack(removed,1)
        preds.append(np.stack(forecasts,1))
    P=np.stack([*preds,cut],1)
    assert np.allclose(P[:12],r['pred']) and np.array_equal(target[:12],r['target'])
    loss=((P-target[:,None])**2).mean((0,2,3))
    rel=[];irr=[];signal=[]
    for j,k in enumerate(kind):
        jump=1+k
        base=np.arange(0,len(P),4)
        assert np.allclose(target[base,j],target[base+3-jump,j])
        assert np.allclose(target[base,j]-target[base+jump,j],target[base+3-jump,j]-target[base+3,j])
        sig=target[base+jump,j]-target[base,j]
        assert np.allclose(np.linalg.norm(sig,axis=1),np.linalg.norm(sig[0]))
        assert np.mean(sig**2)>0
        signal.append((sig**2).mean())
        x=P[:, :,j].reshape(-1,4,8,32)
        rel.append(np.mean(np.stack([(x[:,jump]-x[:,0]-sig[:,None])**2,(x[:,3]-x[:,3-jump]-sig[:,None])**2]),(0,1,3)))
        irr.append(np.mean(np.stack([(x[:,3-jump]-x[:,0])**2,(x[:,3]-x[:,jump])**2]),(0,1,3)))
    rat=np.array([np.mean(rel,0),np.mean(irr,0)])/np.mean(signal)
    assert np.allclose(loss,r['loss']) and np.allclose(rat,r['ratio']) and np.allclose(signal,r['energy'])
    ok=np.array([checks+[True],rat[0]<=.3,rat[1]<=.15,loss<=loss[5]*1.05+.005,loss/loss[7]<=.98])
    assert np.array_equal(ok,r['checks']) and np.array_equal(ok.all(0),r['passed']) and (loss[0]<=.95*loss[6])==r['gain']
    adjusted=target-np.repeat(target.reshape(128,4,8,32).mean(1),4,axis=0)
    ceiling.append(1-((cut+adjusted-target)**2).mean()/loss[7])
for k in ['loss','ratio','checks','passed','gain']:
    vals=np.array([r[k] for r in R])
    print(k,vals.mean(0).round(5))
    if k=='loss':print('sd',vals.std(0,ddof=1).round(5))
print('paired addition to cut',np.mean(ceiling),np.sum(np.array(ceiling)>=.02))
print('fail repeat', [np.flatnonzero(~c).tolist() for c in np.array([r['checks'] for r in R])[:,:,0].T])
