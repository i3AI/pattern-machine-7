from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
generate=runpy.run_path(str(here.parent/'151/run.py'))['run']
def infer(g,train,v,test):
    sign=(g[:,None]==g[train])@(2*v-1)
    log=lambda x:np.logaddexp(x,0)
    odds=sign*np.log(4)
    # Common factor .4 per observation cancels between maps
    t=odds[np.unique(g,return_index=True)[1]]
    return 1/(1+np.exp(-odds[test])),float((log(t)-t/2-np.log(2)).sum())
def run(seed):
    z=generate(seed);r=np.random.default_rng(seed+50000)
    maps={k:m['group'] for k,m in z['distracted']['models'].items() if k in ['first','repeat','direct','smooth','same']}
    maps.update(random=r.permutation(maps['repeat']),independent=np.arange(48),part=z['part'],device=z['device'])
    out=dict(seed=seed,maps=maps,part=[],device=[])
    for trial in range(32):
        ids=r.permutation(48);train,test=ids[:24],ids[24:]
        a=r.integers(2,size=24);flip=r.random(24)<.2
        for w in ['part','device']:
            truth=r.integers(2,size=maps[w].max()+1)[maps[w]]
            v=truth[train]^flip;reward=(v==a).astype(int)
            p={k:infer(g,train,v,test) for k,g in maps.items()}
            models={}
            pairs={k:(k,k) for k in ['independent','first','repeat']}
            pairs.update({k:('first',k) for k in ['direct','smooth','same','random']},adaptive=('first','repeat'),given=('part','device'))
            for k,(u,b) in pairs.items():
                weight=1/(1+np.exp(p[u][1]-p[b][1])) if u!=b else 0.
                y=p[u][0]+weight*(p[b][0]-p[u][0])
                correct=np.where(abs(y-.5)<1e-12,.5,(y>.5)==truth[test])
                models[k]=dict(weight=weight,accuracy=correct.mean(),reward=.2+.6*correct.mean(),error=((y-truth[test])**2).mean(),pred=y)
            out[w].append(dict(train=train,test=test,actions=a,rewards=reward,target=truth[test],models=models))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(5600,5620)],default=lambda x:x.tolist(),allow_nan=False))
