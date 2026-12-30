from run import *
from pm7.integrated.r462.recall import Recall
R=json.loads((here/'results.json').read_text())
refs=json.loads((here.parent/'452/results.json').read_text())
assert [v['seed'] for v in R]==list(range(43200,43220))
for v,ref in zip(R,refs):
    seed=v['seed'];log=list(map(np.array,v['log']));ex={(e['j'],e['k']):e for e in v['examples']}
    assert v['delta']<1e-9 and v['initial']==ref['initial']
    ch=Recall(seed);past=[];t=0;events=[];previous={}
    for j,visit in enumerate(stream(seed,np.array(v['initial']))):
        for k,(x,y) in enumerate(visit):
            bank,snap,i,l,retro=v['choices'][t]
            assert not set(bank[1:-1]).intersection(snap[1:-1])
            if not k:known=set(bank[1:-1])
            p,ri,_,_=ch.predict()
            assert retro==ri
            current={};z=y[:32].mean(0);goal=y[32::2].mean(0)
            last=ch.hist[-1] if ch.hist else np.zeros(8)
            for keys,ws in [(bank,ch.stored()),(snap,ch.snap)]:
                assert len(keys)==len(ws)+2 and keys[0]==0 and keys[-1]==-1
                assert len(keys)==len(set(keys))
                for key,w in zip(keys[1:-1],ws):
                    if key in previous:assert previous[key] is w
                    assert all(other==key or w is not old for other,old in previous.items() if other in keys)
                    current[key]=w
            previous=current
            preds={q:last@w for q,w in current.items()};preds.update({0:p[5],-1:p[2]})
            def loss(q):
                if q and (len(past)<2 or any(q not in a for a,b in past)):return np.inf
                return sum(np.linalg.norm(a[q]-b)**2 for a,b in past)
            assert min(bank,key=loss)==i and min(snap,key=loss)==l
            s=np.stack([preds[i],p[0],preds[l],p[2],p[3],p[5],-preds[i],preds[min(bank[:-1],key=loss)]])
            line=log[j][k]
            assert np.allclose(((s-goal)**2).mean(1),line[:8])
            assert np.isclose(min(np.mean((preds[q]-goal)**2) for q in bank[:-1]),line[8])
            assert line[12]==(i in known)
            assert np.isclose(line[11],np.mean((y[32::2]-y[:16].mean(0))**2))
            if (j,k) in ex:
                e=ex[j,k];assert np.allclose(e['slow'],s) and np.array_equal(e['goal'],goal)
                assert np.array_equal(x[:16],e['x']) and np.array_equal(y[:16],e['y'])
                u=np.column_stack((np.ones(16),x[:16]));query=np.column_stack((np.ones(16),x[32::2]))
                assert np.array_equal(query,e['query']) and np.array_equal(y[32::2],e['target'])
                for m in (0,1):
                    opts=np.array(e['options'])
                    if not m:
                        extra=np.zeros((9,8));extra[0]=preds[i];opts=np.concatenate((opts,extra[None]))
                    err=((u@opts-y[:16])**2).sum((1,2))
                    prob=np.exp((err.min()-err)/.6)
                    prior=np.average(opts,axis=0,weights=prob)
                    result=query@np.linalg.solve(u.T@u+24*np.eye(9),u.T@y[:16]+24*prior)
                    assert np.allclose(result,e['pred'][m])
                assert np.allclose(((np.array(e['pred'])-y[32::2])**2).mean((1,2)),line[9:12])
            past=(past+[(preds,z)])[-2:];t+=1
            event=ch.observe(z)
            if event is not None:events.append([j,k,*event[:2]])
    assert json.loads(json.dumps(events,default=lambda x:x.tolist()))==v['events']
    for key,val in score(log,ref).items():assert np.array_equal(v[key],val)
    print(seed,np.where(np.logical_not(v['tests']))[0],np.where(np.logical_not(v['ret']))[0],len(events),[round(log[j][3:8,0].mean(),3) for j in [10,11]])
for key in ['tests','ret','retained','recall','passes','viable','simple']:print(key,np.sum([v[key] for v in R],0))
for j in (10,11):
    for sl in [slice(0,3),slice(3,8),slice(-32,None)]:
        a=np.stack([np.array(v['log'][j])[sl].mean(0) for v in R])
        print(j,sl,a.mean(0).round(4),a.std(0).round(4))
