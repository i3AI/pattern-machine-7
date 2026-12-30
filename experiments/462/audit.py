from run import *
R=json.loads((here/'results.json').read_text())
refs=json.loads((here.parent/'452/results.json').read_text())
assert [v['seed'] for v in R]==list(range(43200,43220))
def ridge(h):
    if len(h)<2:return np.zeros((8,8))
    x=h[:-1];return np.linalg.solve(x.T@x+.001*len(x)*np.eye(8),x.T@h[1:])
for v,ref in zip(R,refs):
    seed=v['seed'];log=list(map(np.array,v['log']));ex={(e['j'],e['k']):e for e in v['examples']}
    assert v['delta']<1e-9 and v['initial']==ref['initial']
    history=[];bank=[];snap=[];rng=np.random.default_rng([seed,462]);age=0
    zero=np.zeros((8,8));pending=[];events={(e[0],e[1]):e[2:] for e in v['events']}
    for j,visit in enumerate(prev.stream(seed,np.array(v['initial']))):
        if j==9:
            frozen=[w for h,w in bank];assert np.allclose(frozen,v['frozen'])
        for k,(x,y) in enumerate(visit):
            t=len(history);z=y[:32].mean(0);goal=y[32::2].mean(0)
            h=np.array(history) if history else np.zeros((1,8))
            recent=ridge(h[-33:]);last=h[-1]
            def choose(ws):
                losses=[np.sum((h[-3:][:-1]@w-h[-3:][1:])**2) if len(h)>1 else 0 for w in ws]
                return np.argmin(losses)
            weights=[zero,*[w for _,w in bank]]
            candidates=[*weights,recent];samples=[zero,*snap,recent]
            i=choose(candidates);l=choose(samples)
            line=log[j][k]
            assert [i,l,len(bank)]==line[14:17].tolist()
            b=last@candidates[i]
            check=[zero,*frozen] if j==9 else weights
            f=last@check[choose(check)] if j==9 else b
            p=np.stack([b,last@samples[l],last@recent,last@ridge(h),-b,last@zero,f])
            assert np.allclose(p,v['forecasts'][t]) and np.allclose(((p-goal)**2).mean(1),line[:7])
            assert np.isclose(min(np.mean((last@w-goal)**2) for w in check),line[13])
            if (j,k) in ex:
                e=ex[j,k];assert np.allclose(e['h'],h[-3:]) and np.allclose(e['slow'],p)
                assert np.array_equal(e['goal'],goal) and np.array_equal(e['target'],y[32::2])
                u=np.column_stack((np.ones(16),x[:16]))
                for m,index in enumerate([0,1,2,None,None,4]):
                    if m==4:
                        assert np.allclose(e['pred'][m],y[:16].mean(0));continue
                    opts=np.array(e['options'])
                    if index is not None:
                        opt=np.zeros((9,8));opt[0]=p[index];opts=np.concatenate((opts,opt[None]))
                    err=((u@opts-y[:16])**2).sum((1,2))
                    prop=np.exp((err.min()-err)/.6);prior=np.average(opts,axis=0,weights=prop)
                    mat=np.linalg.solve(u.T@u+24*np.eye(9),u.T@y[:16]+24*prior)
                    assert np.allclose(np.array(e['query'])@mat,e['pred'][m])
                assert np.allclose(((np.array(e['pred'])-y[32::2])**2).mean((1,2)),line[7:13])
            history.append(z)
            if not t:continue
            best=min(np.mean((last@w-z)**2) for w in weights)
            for X,w,s in pending:s.append(best-np.mean((last@w-z)**2))
            ok=False
            if pending and len(pending[0][-1])==2:
                X,w,s=pending.pop(0)
                ok=min(s)>=.01
                if ok:
                    merge,margins,accepted=events[j,k]
                    assert np.allclose(margins,s) and np.allclose(accepted,w)
                    if len(bank)==6:
                        a,d,cost=merge;xx=bank[a][0]+bank[d][0]
                        W=np.linalg.solve(xx[0]+.001*xx[2,0,0]*np.eye(8),xx[1])
                        assert np.isclose(cost,sum(np.trace((W-bank[q][1]).T@bank[q][0][0]@(W-bank[q][1])) for q in [a,d]))
                        bank[a]=(xx,W);bank.pop(d)
                    bank.append((X,w));pending.clear();age=0
            assert ok==((j,k) in events)
            if not ok:age+=1
            if t>=32 and age>=16:
                block=np.array(history[-33:]);u=block[:-1]
                pending.append((np.stack((u.T@u,u.T@block[1:],32*np.ones((8,8)))),ridge(block),[]))
            if t%32==0:
                w=ridge(np.array(history[-33:]))
                if t<=192:snap.append(w)
                else:
                    n=rng.integers(t//32)
                    if n<6:snap[n]=w
    for key,val in score(log,ref).items():assert np.array_equal(v[key],val)
    print(seed,np.where(np.logical_not(v['tests']))[0],np.where(np.logical_not(v['ret']))[0],len(v['events']),log[9][3:8,:4].mean(0).round(3))
for key in ['tests','ret','retained','recall','passes','viable','simple']:print(key,np.sum([v[key] for v in R],0))
for j,sl in [(2,slice(-32,None)),(9,slice(0,3)),(9,slice(3,8)),(9,slice(-32,None))]:
    x=np.stack([np.array(v['log'][j])[sl].mean(0) for v in R])
    print(j,sl,x.mean(0).round(4),x.std(0).round(4))
