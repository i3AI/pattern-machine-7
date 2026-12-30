from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
def old(n):return runpy.run_path(str(here.parent/str(n)/'run.py'))
def physical(P,g):
    R=P@np.eye(g.max()+1)[g];Q=R[np.unique(g,return_index=True)[1]]
    assert np.allclose(R,Q[g])
    return Q
def worlds():
    P,g,states=old(185)['dynamics']();P[:,1]=P[:,0];P[:,0]=np.eye(len(g))
    d=np.array([min(abs(i-j),8-abs(i-j))-1 for i,j in states])
    yield 'ring',physical(P,g),d[np.unique(g,return_index=True)[1]]
    P,g,_,_=old(191)['dynamics']()
    yield 'stock',physical(P,g),np.arange(12)%4
    P=np.zeros((64,2,64))
    for i in range(64):
        for b in range(2):
            for z in range(2):P[i,b,(i*2)%64+((i%2)^b^z)]=[.8,.2][z]
    yield 'register',P,np.arange(64)%4
    yield 'dial',physical(old(198)['env'](1),np.arange(32)//2),np.arange(16)//4
def partition(X):
    _,ix,j=np.unique(X.round(10),axis=0,return_index=True,return_inverse=True)
    return np.argsort(np.argsort(ix))[j]
def pooled(g):
    H=np.eye(g.max()+1)[g];return H.T/H.sum(0)[:,None]
def run(seed,name,P,g):
    n=len(P);rng=np.random.default_rng(seed);detail=np.arange(n)
    phases=[]
    for c in [g,detail,g]:
        labels=rng.permutation(64)[:c.max()+1][c,None]>>np.arange(6)&1
        goals=rng.random((c.max()+1,32))[c];m=partition(labels)
        assert np.allclose((pooled(m)@goals)[m],goals)
        phases.append(dict(labels=labels,goals=goals,m=m))
    out=dict(seed=seed,world=name,n=n,edges=np.count_nonzero(P),phases=phases,models={})
    for key in ('detail','universal','revised','once','frozen'):
        cache={};tables={};total=0;rows=[];reg=[]
        for ix,phase in enumerate(phases):
            m=detail if key in ('detail','universal') else phases[0 if key=='frozen' else ix]['m']
            v=pooled(m)@phase['goals'];actual=phase['goals'];sizes=[len(v)];terms=actions=0;examples=[]
            for h in range(6):
                oldkey=m.tobytes()
                if key=='detail':s=m;Q=P
                else:
                    if oldkey not in cache:
                        R=P@np.eye(m.max()+1)[m]
                        cache[oldkey]=R,partition(R.reshape(n,-1))
                    R,s=cache[oldkey]
                    if key=='once' and h:s=m
                    k=(oldkey,s.tobytes())
                    if k not in tables:tables[k]=np.einsum('ji,iak->jak',pooled(s),R)
                    Q=tables[k]
                q=Q@v;v=q.max(1);act=q.argmax(1)[s];true=P@actual
                actual=np.where(act,true[:,1],true[:,0])
                examples.append(dict(mapping=s,q=q[:,:,0],target=true[:,:,0],action=act[:,0]))
                m=s;sizes.append(len(v));terms+=np.count_nonzero(Q);actions+=2*len(v)
            if key=='detail':phase['opt']=actual
            loss=phase['opt']-actual;assert loss.min()>-1e-9
            if key in ('revised','universal'):assert np.max(np.abs(loss))<1e-8
            total+=terms*32;reg.append(loss.mean())
            rows.append(dict(sizes=sizes,terms=terms,actions=actions,regret=loss.mean(),worst=loss.max(),examples=examples))
        scans=len(cache)*np.count_nonzero(P)
        out['models'][key]=dict(stages=rows,scans=scans,stored=sum(np.count_nonzero(t) for t in tables.values()) if key!='detail' else np.count_nonzero(P),cost=total+scans,regret=np.mean(reg),change=reg[1])
    for d in out['models'].values():d['fraction']=d['cost']/out['models']['detail']['cost']
    return out
if __name__=='__main__':
    rows=[run(12900,name,P,g) for name,P,g in worlds()]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
