from pathlib import Path
import runpy,numpy as np,json
here=Path(__file__).resolve().parent
prev=runpy.run_path(str(here.parent/'231/run.py'))
def keys(P,lamp):
    n=len(P);R=P.transpose(2,1,0)*.5
    assert np.allclose(R.sum((1,2)),1)
    maps={};widths={}
    for k,T in [('forward',P),('back',R),('both',np.concatenate([P,R],axis=1))]:
        m=lamp.astype(int);widths[k]=[]
        for i in range(6):
            z=T@np.eye(m.max()+1)[m];widths[k].append(1+z.shape[1]*z.shape[2])
            m=prev['base']['partition'](np.column_stack((m,z.reshape(n,-1))).round(14))
            if not i and k=='both':maps['oneBoth']=m
        maps[k]=m
    u=v=lamp[:,None];D=[v]
    for i in range(6):
        y=P@v;z=R@u;D.extend([y.reshape(n,-1),z.reshape(n,-1)])
        v=y.mean(1);u=z.sum(1)
    maps['directBoth']=prev['signature'](D)
    return maps,widths
if __name__=='__main__':
    prev['case'].__globals__['keys']=keys
    rng=np.random.default_rng(13200)
    rows=[prev['run'](rng,*w) for w in prev['base']['worlds']()]
    old=json.loads((here.parent/'231/results.json').read_text())
    for row,original in zip(rows,old):
        for c,d in zip(row['cases'],original['cases']):
            assert np.array_equal(c['models']['forward']['match'],d['models']['repeat']['match'])
            if row['world']=='ring' and d['models']['repeat']['groups']==16:assert c['models']['both']['groups']<=16
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

