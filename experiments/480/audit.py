from run import *
R=load(480);assert [q['seed'] for q in R]==list(range(43200,43220))
def answer(x,i):
    block=x[i:i+17]
    return np.stack([block[1:].mean(0),np.abs(np.diff(block,axis=0)).mean(0)])
purity=[]
for r,v,z,ref,q in zip(*map(load,[463,465,470,478]),R):
    ch=prev.prev.prev.prev.prev.prev.prefix(r,v,z);seed=q['seed']
    s,p,b,t,cut=prev.data(ch,seed)
    assert np.allclose(b,ref['banks'][0])
    for ex in ref['examples']:
        assert np.allclose(p[ex['i']],np.array(ex['pred'])[:2,0])
    centers=[[] for _ in range(3)];counts=[[] for _ in range(3)]
    records=[]
    for i in range(31,len(s)-16,16):
        x=s[i-15:i+1];diff=np.abs(np.diff(s[i-16:i+1],axis=0))
        feat=[np.concatenate([np.log(1+(x-p[i-h-15:i-h+1,j])**2).mean(0) for j,h in enumerate((2,6))]),np.r_[x.mean(0),np.std(x,0)],np.r_[diff.mean(0),np.mean(diff*diff,0)]]
        if i<cut+1024:
            for C,N,f in zip(centers,counts,feat):
                dist=[np.sum((c-f)**2) for c in C]
                if len(C)<4 and (not C or min(dist)>.25**2):C.append(f.copy());N.append(1)
                else:
                    j=np.argmin(dist);C[j]=(N[j]*C[j]+f)/(N[j]+1);N[j]+=1
        edges=[0,1024,1024+cut,2048+cut,len(s)]
        for j,(a,d) in enumerate(zip(edges,edges[1:])):
            if i-21>=a and i+16<d:records.append((i,j,feat))
    train=[row for row in records if row[1]<2];test=[row for row in records if row[1]>=2]
    assert np.array_equal(q['I'],[i for i,_,_ in test])
    assert np.allclose(q['feature'],[f for _,_,f in test])
    y=np.stack([answer(s,i) for i,_,_ in train])
    dom=np.array([j-2 for _,j,_ in test]);assert np.array_equal(dom,q['domain'])
    forecasts=[];rates=[]
    for k,C in enumerate(centers):
        assert np.allclose(C,np.array(q['prototypes'][k])[:len(C)])
        def assign(rows):return np.array([np.argmin([np.sum((f[k]-c)**2) for c in C]) for _,_,f in rows])
        source=assign(train);ids=assign(test)
        assert np.array_equal(ids,np.array(q['states'])[:,k])
        table=np.stack([y[source==j].mean(0) if j in source else y.mean(0) for j in range(4)])
        assert np.allclose(q['tables'][k],table)
        forecasts.append(table[ids])
        rates.append(sum(max(np.mean(ids[dom==l]==j) for l in [0,1]) for j in range(4))/2)
    purity.append(rates)
    order=np.random.default_rng([seed,480]).permutation(len(test))
    assert np.array_equal(order,q['order'])
    forecasts.extend([forecasts[0][order],np.stack([y[np.array([j for _,j,_ in train])==k].mean(0) for k in dom]),np.tile(y.mean(0),(len(dom),1,1)),np.stack([answer(s,i-16) for i,_,_ in test])])
    pred=np.stack(forecasts,1);target=np.stack([answer(t,i) for i,_,_ in test])
    assert np.allclose(target,q['target']) and np.allclose(pred,q['pred'])
    e=np.mean((pred-target[:,None])**2,3)
    m=np.stack([e[dom==k].mean(0) for k in [0,1]])
    assert np.allclose(q['means'],m) and np.allclose(q['early'],[e[dom==k][:4].mean(0) for k in [0,1]])
    a=m.mean(0);pool=a.mean(1)
    for j,k in enumerate([0,1,2,4]):
        ok=[a[k,h]<=.9*min(a[3,h],a[5,h]) for h in [0,1]]
        ok.extend(m[l,k,h]<=1.1*m[l,5,h]+.005 for l in [0,1] for h in [0,1])
        ok.append(pool[k]<=1.05*pool[6]+.005)
        assert ok==q['checks'][j] and all(ok)==q['passed'][j]
    assert q['prefer']==all(pool[0]<=.95*pool[k] for k in [1,2])
print('balanced purity',np.mean(purity,0))
for key in ['means','early']:
    m=np.array([q[key] for q in R]);print(key,m.mean(0).round(4),m.mean((1,3)).std(0,ddof=1).round(4))
print('failed gates',np.sum(~np.array([q['checks'] for q in R]),0))
print('passes',np.sum([q['passed'] for q in R],0),'prefer',sum(q['prefer'] for q in R))
