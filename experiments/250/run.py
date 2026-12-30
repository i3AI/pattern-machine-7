from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'))
identity=base['old'](190)['identity'];part=base['partition'];pool=base['pooled']
demo=[0,31,32,63,64,95]
def select(Y,k):
    n=len(Y);bank=[];ids=[];cost=0
    if k in ('detail','universal'):return [np.arange(n)],[0]*96,0
    for y in Y.T:
        if k=='frozen' and bank:ids.append(0);continue
        for i,m in enumerate(bank):
            cost+=n
            if np.array_equal(y,y[np.unique(m,return_index=True)[1]][m]):
                ids.append(i);break
        else:
            cost+=n
            q=part(np.column_stack((bank[-1] if bank else np.zeros(n),y)))
            if bank:assert q.max()>bank[-1].max()
            bank.append(q);ids.append(len(bank)-1)
    return bank,ids,cost
def score(P,B,Y,opt,k,g,goals,test):
    n=len(P);bank,ids,checks=select(Y,k);ids=np.array(ids)
    cache={};tables={};edges=0;loss=np.zeros(96);sizes=[];cases={};value=np.zeros((len(test),96));achieved=value.copy()
    for l,m in enumerate(bank):
        ix=np.flatnonzero(ids==l);actual=goals[:,ix];v=pool(m)@Y[:,ix];path=[int(m.max()+1)]
        for h in range(6):
            if k=='detail':s=m;Q=B
            else:
                key=m.tobytes()
                if key not in cache:
                    R=B@np.eye(m.max()+1)[m];cache[key]=R,None
                R,s=cache[key]
                if k=='once' and h:s=m
                elif s is None:
                    s=part(identity(R)[:,None]);cache[key]=R,s
                loc=(key,s.tobytes())
                if loc not in tables:tables[loc]=np.einsum('ji,iak->jak',pool(s),R)
                Q=tables[loc]
            q=Q@v;v=q.max(1);a=q.argmax(1)[s[g]]
            true=P@actual;actual=np.where(a,true[:,1],true[:,0])
            edges+=len(ix)*np.count_nonzero(Q);m=s;path.append(len(v))
        value[:,ix]=v[m[g[test]]];achieved[:,ix]=actual[test]
        loss[ix]=(opt[:,ix]-actual)[test].mean(0)
        assert np.min(opt[:,ix]-actual)>-1e-9
        for col,j in enumerate(ix):
            if j in demo:cases[int(j)]=dict(mapping=m[g][test],q=q[m[g][test],:,col],target=true[test,:,col],action=a[test,col],reward=Y[g[test],j])
        sizes.append(path)
    scans=len(cache)*np.count_nonzero(B)
    return dict(value=value,achieved=achieved,cost=edges+scans+checks,edges=edges,scans=scans,checks=checks,pairs=sum(s is not None for R,s in cache.values())*n*(n-1)//2,stored=sum(np.count_nonzero(Q) for Q in tables.values()) or np.count_nonzero(B),ids=ids,sizes=sizes,loss=loss,regret=loss.reshape(3,32).mean(1),cases=[cases[j] for j in demo])
a=base['old'](233);agg=base['old'](235)['pool']
def run(rng,P,d):
    n=len(P);s=rng.permutation(2*n)//2;T=P[s][:,:,s]/2
    C,examples=a['sample'](T,rng);F,R=a['estimate'](C)
    dist=np.maximum(abs(F[:,None]-F[None,:]).sum(-1).max(-1)/2,abs(R[:,None]-R[None,:]).sum((2,3))/2)
    joint=part(a['cluster'](dist)[:,None])
    support=np.sort([rng.choice(np.flatnonzero(s==i)) for i in range(n)])
    test=np.setdiff1d(np.arange(2*n),support)
    assert np.array_equal(np.sort(s[test]),np.arange(n))
    goals=[]
    for b in [d,np.arange(n),d]:
        for _ in range(32):
            while True:
                y=rng.integers(2,size=b.max()+1)[b[s]]
                if np.ptp(y):break
            goals.append(y)
    goals=np.array(goals).T
    opt=goals
    for _ in range(6):O=T@opt;opt=O.max(1)
    M={};labels=goals[support];idx=np.arange(2*n)
    for name in ('joint','flat','once','static','raw','nearest','given'):
        g=s if name=='given' else idx if name in ('raw','nearest') else joint
        A=np.eye(g.max()+1)[g[support]];freq=A.sum(0)[:,None]
        Y=np.where(freq>0,A.T@labels/np.maximum(freq,1),labels.mean(0))
        if name=='nearest':Y[test]=labels[dist[test][:,support].argmin(1)]
        B=a['estimate'](agg(C,g))[0]
        mode=dict(flat='detail',raw='detail',nearest='detail',static='frozen',once='once').get(name,'revised')
        result=score(T,B,Y,opt,mode,g,goals,test)
        result.update(mse=np.mean((Y[g[test]]-goals[test])**2),groups=len(Y),local=g,initialPairs=0 if name=='raw' or name=='given' else n*n if name=='nearest' else n*(2*n-1))
        M[name]=result
    f=len(support)/len(s);mean=labels.mean(0)
    M['corrected']={**M['raw'],'value':np.clip((M['raw']['value']-(1-f)*mean)/f,0,1)}
    for name,res in M.items():
        v=opt[test];q=res.pop('value').clip(0,1);a0=res.pop('achieved')
        value=(v-q)**2/2;policy=q*(v-a0);loss=value+policy
        assert np.allclose(loss,(1+v**2)/2-(q*a0+(1-q**2)/2))
        assert loss.min()>-1e-9
        res.update(integrated=loss.mean(),phases=loss.reshape(n,3,32).mean((0,2)),valuation=value.mean(),policy=policy.mean(),price=q[:,demo].T,earned=a0[:,demo].T)
    J=M['joint'];U=M['corrected']
    passed=bool(max(J['phases'])<=.005 and M['raw']['phases'][1]-J['phases'][1]>=.01)
    need=bool(J['integrated']+.005<=min(U['integrated'],M['nearest']['integrated']))
    sufficient=bool(max(U['phases']-J['phases'])<=.005)
    saving=bool(J['cost']<=.75*U['cost'] and J['integrated']<=U['integrated']+.005)
    return dict(models=M,passed=passed,need=need,sufficient=sufficient,saving=saving,n=n,s=s,support=support,test=test,labels=labels[:,demo].T,truth=goals[test][:,demo].T,oracle=O[test][:,:,demo].transpose(2,0,1),practice=examples,minimum=C.sum(2).min())
if __name__=='__main__':
    worlds=list(base['worlds']())
    rows=[dict(seed=i,**{name:run(np.random.default_rng([i,j]),P,g) for j,(name,P,g) in enumerate(worlds)}) for i in range(15000,15020)]
    old=base['old'](249)
    for j,(name,P,g) in enumerate(worlds):
        ref=old['run'](np.random.default_rng([15000,j]),P,g)
        for k,m in ref['models'].items():
            curr=rows[0][name]['models'][k]
            assert np.array_equal(m['loss'],curr['loss']) and m['cost']==curr['cost']
            for i,case in enumerate(m['cases']):
                assert np.allclose(case['q'].max(1),curr['price'][i])
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

