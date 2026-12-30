from run import *
R=json.loads((here/'results.json').read_text())
for row in R:
    d=row['domain'];y=old.data(d)[old.order(d,row['shuffle'])]
    f=old.features(y);z=old.encode(f)
    for l,lead in enumerate((1,4)):
        tr=np.arange(2048,4096-lead)
        t=old.scale(f['Joint'],f['Joint'][tr+lead])
        forecasts=[np.zeros_like(t),t]
        for v in z.values():
            x=old.scale(v,v[tr]);u=x[tr]
            w=np.linalg.solve(u.T@u/len(u)+.01*np.eye(u.shape[1]),u.T@t[tr+lead]/len(u))
            forecasts.append(x@w)
        logs=[]
        for k,(idx,opts,side) in enumerate(pairs(d,lead)):
            assert np.array_equal(opts[:,0],idx+lead) and np.array_equal(np.sort(opts[:,1]),opts[:,0])
            assert np.all(abs(opts[:,0]-opts[:,1])>=16) and np.all(opts//64==idx[:,None]//64)
            p=np.stack([v[idx] for v in forecasts],1)
            q=t[opts]
            sim=np.einsum('nmd,nkd->nmk',p,q)/(np.linalg.norm(p,axis=2)[:,:,None]*np.linalg.norm(q,axis=2)[:,None,:]).clip(1e-12)
            logs.append(.5+.5*np.sign(sim[:,:,0]-sim[:,:,1]))
            if k%6==0:
                e=row['examples'][8*l+k//6]
                assert np.allclose(e['pred'],p[0]) and np.array_equal(y[idx[0]],e['block'])
                assert np.allclose(e['scores'],sim[0][:,::1 if not side[0] else -1])
                assert np.allclose(e['target'],t[e['choices']]) and e['choices'][e['side']]==idx[0]+lead
        assert np.array_equal(np.vstack(logs).reshape(8,-1,12),row['logs'][l])
eligible=[]
for a,b in ((R[0],R[1]),(R[2],R[3])):
    acc,ctrl=[np.stack([np.mean(v,1) for v in r['logs']]) for r in (a,b)]
    x=acc.mean(1);y=ctrl.mean(1);n=(acc>=.575).sum(1)
    good=(x>=.60)&(y<=.55)&(n>=6)
    assert np.array_equal(a['good'],good) and np.allclose(x,a['acc']) and np.allclose(y,a['control'])
    assert [a['near'],a['far']]==good[:,2:10].any(1).tolist()
    eligible.append(good)
    print(a['domain'])
    for j,k in enumerate(a['names']):print(k,x[:,j].round(4),n[:,j],y[:,j].round(4),good[:,j],(x[:,j]-np.maximum(x[:,2],x[:,8])).round(3))
print('common',np.where(np.all(eligible,(0,1))))
