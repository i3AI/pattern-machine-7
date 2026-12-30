from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'160/run.py'))
ev,post=a['evidence'],a['post']
def solve(ms,t,x,v,test):
    scores=[];pred=[]
    for g in ms:
        b=np.unique(g,return_inverse=True)[1]
        l,h=np.bincount(2*b[x]+t[x],weights=2*v-1,minlength=2*(b.max()+1)).reshape(-1,2).T
        scores.append([ev(l+h).sum(),ev(l-h).sum(),(ev(l)+ev(h)).sum()])
        u=b[test];q=t[test]
        pred.append([post((l+h)[u]),post((l-h)[u]*(1-2*q)),post(np.where(q,h[u],l[u]))])
    scores=np.array(scores);pred=np.array(pred)
    for k,prior in dict(full=[.25,.25,.5],best=[.25,.25,.5],force=[.5,.5,0],alone=[0,0,1]).items():
        w=np.exp(scores-scores.max())*prior;w/=w.sum()
        if k=='best':
            idx=w.sum(1).argmax();w[np.arange(len(w))!=idx]=0;w/=w.sum()
        yield k,(w[:,:,None]*pred).sum((0,1)),w
def run(seed):
    z=a['run'](seed);x=z['stream'];rates=np.bincount(x[:-1],weights=x[:-1]==x[1:],minlength=64)/np.maximum(1,np.bincount(x[:-1],minlength=64))
    out=dict(seed=seed,stream=x,maps={},fallback=[],shared=[],independent=[])
    for k,(ms,t) in z['maps'].items():
        if len(set(t))!=2:t=(rates>rates.mean()).astype(int);out['fallback'].append(k)
        out['maps'][k]=(ms,t)
    for w in ['shared','independent']:
        for trial in z[w]:
            row={k:v for k,v in trial.items() if k!='models'};y=row['target'];v=(row['actions']==row['rewards']).astype(int);models={}
            for name,(ms,t) in out['maps'].items():
                for k,p,weights in solve(ms,t,row['train'],v,row['test']):
                    acc=np.where(abs(p-.5)<1e-12,.5,(p>.5)==y).mean()
                    models[name+'_'+k]=dict(pred=p,weights=weights,accuracy=acc,error=((p-y)**2).mean(),risk=.25+((p-.5)**2).mean(),mass=weights[:,:2].sum(),top=weights.sum(1).max())
            out[w].append(dict(row,models=models))
    out['mean']={w:{k:{s:np.mean([t['models'][k][s] for t in out[w]]) for s in ['accuracy','error','risk','mass','top']} for k in models} for w in ['shared','independent']}
    out['loss']={k:np.mean([out['mean'][w][k]['error'] for w in out['mean']]) for k in models}
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(6400,6420)],default=lambda x:x.tolist(),allow_nan=False))
