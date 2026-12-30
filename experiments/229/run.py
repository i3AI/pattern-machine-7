from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'))
identity=base['old'](190)['identity'];part=base['partition'];pool=base['pooled']
demo=[0,31,32,63,64,95]
def simulate(r,P,g):
    n=len(P);c=np.zeros_like(P);cdf=P.cumsum(2);i=r.integers(n)
    for a,u in zip(r.integers(2,size=32768),r.random(32768)):
        j=cdf[i,a].searchsorted(u);c[i,a,j]+=1;i=j
    tot=c.sum(2,keepdims=True);B=np.divide(c,tot,out=np.ones_like(P)/n,where=tot>0)
    goals=[]
    for d in (g,np.arange(n),g):
        for _ in range(32):
            while True:
                y=r.integers(2,size=d.max()+1)[d]
                if np.ptp(y):break
            goals.append(y)
    return B,np.array(goals).T,tot.min()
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
def score(P,B,Y,opt,k):
    n=len(P);bank,ids,checks=select(Y,k);ids=np.array(ids)
    cache={};tables={};edges=0;loss=np.zeros(96);sizes=[];cases={}
    for l,m in enumerate(bank):
        ix=np.flatnonzero(ids==l);actual=Y[:,ix];v=pool(m)@actual;path=[int(m.max()+1)]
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
            q=Q@v;v=q.max(1);a=q.argmax(1)[s]
            true=P@actual;actual=np.where(a,true[:,1],true[:,0])
            edges+=len(ix)*np.count_nonzero(Q);m=s;path.append(len(v))
        loss[ix]=(opt[:,ix]-actual).mean(0)
        assert np.min(opt[:,ix]-actual)>-1e-9
        for col,j in enumerate(ix):
            if j in demo:cases[int(j)]=dict(mapping=m,q=q[:,:,col],target=true[:,:,col],action=a[:,col])
        sizes.append(path)
    scans=len(cache)*np.count_nonzero(B)
    return dict(cost=edges+scans+checks,edges=edges,scans=scans,checks=checks,pairs=sum(s is not None for R,s in cache.values())*n*(n-1)//2,stored=sum(np.count_nonzero(Q) for Q in tables.values()) or np.count_nonzero(B),ids=ids,sizes=sizes,loss=loss,regret=loss.reshape(3,32).mean(1),cases=[cases[j] for j in demo])
def run(seed,worlds):
    row=dict(seed=seed)
    for i,(name,P,g) in enumerate(worlds):
        B,Y,minimum=simulate(np.random.default_rng([seed,i]),P,g)
        opt=Y
        for _ in range(6):opt=(P@opt).max(1)
        M={k:score(P,P if k=='given' else B,Y,opt,k) for k in ['detail','universal','revised','once','frozen','given']}
        for k,d in M.items():
            d['pass']=bool(np.all(d['regret']<=M['detail']['regret']+.005) and M['frozen']['regret'][1]-d['regret'][1]>=.01 and d['cost']<=.75*M['detail']['cost'])
            d['gain']=bool(np.all(d['regret']<=M['once']['regret']+.005) and d['cost']<=.8*M['once']['cost'])
        row[name]=dict(n=len(P),minimum=minimum,models=M,inputs=Y[:,demo].T)
    return row
if __name__=='__main__':
    worlds=list(base['worlds']())
    rows=[run(i,worlds) for i in range(13000,13020)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
