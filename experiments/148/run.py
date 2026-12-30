from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'147/run.py'))
freq,models,merge,equiv,code=[alg[k] for k in ('freq','models','merge','equiv','code')]
def run(seed):
    r=np.random.default_rng(seed);t=r.permutation([0]*12+[1]*10+[2]*2)
    side=np.zeros(24,int)
    for i in range(3):side[r.permutation(np.where(t==i)[0])[::2]]=1
    allowed=np.flatnonzero((side[:,None]==side).ravel());test=np.setdiff1d(np.arange(576),allowed)
    a,b=t[:,None],t[None,:];z=np.where((a==1)|(b==1),1,2*((a==2)&(b==2))).ravel()
    test=test[np.argsort(z[test]!=2,kind='stable')];special=z[allowed]==2;assert special.sum()==2
    lamps=r.permutation(12)[:3];noise=r.random((288,76))<.15;draw=r.integers(12,size=noise.shape)
    order=r.permutation(288);out=dict(seed=seed,classes=t,lamps=lamps,test=test[:24],allowed=allowed,rare=special)
    for name,label in [('rare',z),('control',z%2)]:
        truegroups=t if name=='rare' else t%2;truth=np.eye(12)[lamps[label[test]]]*.85+.15/12
        obs=np.where(noise,draw,lamps[label[allowed],None])
        pilot=np.eye(12)[obs[:,:4]].sum(1);p=freq(pilot.sum(0))
        surprise=(-np.log2(p[obs[:,:4]])).max(1);consistent=(pilot*np.log2(np.maximum(pilot,1)/4/p)).sum(1)
        d=dict(truth=truth[:24],pilot=obs[:,:4],surprise=surprise,consistent=consistent)
        for method,score in [('uniform',None),('surpriseOnly',surprise),('consistentOnly',consistent)]:
            n=np.full(288,7 if score is None else 4)
            if score is not None:n[order[np.argsort(-score[order],kind='stable')[:12]]]=76
            C=np.zeros((576,12));i,j=np.where(np.arange(76)<n[:,None]);np.add.at(C,(allowed[i],obs[i,j]),1)
            assert C.sum()==2016 and not C[test].any()
            row=dict(n=n,exposures=n[special],models={})
            def evaluate(g,u,rows):
                H=merge(C,rows);pred=freq(H)[rows[test]];tv=abs(pred-truth).sum(1)/2
                return dict(g=g,u=u,correct=equiv(g,truegroups) and equiv(rows,label),tv=tv.mean(),rare=tv[:2],outputs=pred[:24])
            for mode in ['weighted','balanced']:
                A=C.copy()
                if mode=='balanced':A[allowed]*=7/n[:,None]
                M=models(A.reshape(24,24,12));best=min((v for v in M if v[1]),key=lambda v:code(merge(C,M[v][3]),*v)[0])
                row['models'][mode]=evaluate(*M[best][1:])
                row['models'][mode]['available']=any(equiv(g,truegroups) and equiv(idx,label) for (_,g,u,idx) in M.values())
            rule=np.array([[0,1,0],[1,1,1],[0,1,2]]) if name=='rare' else np.array([[0,1],[1,1]])
            row['models']['true']=evaluate(truegroups,rule.ravel(),label)
            d[method]=row
        out[name]=d
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(5000,5020)],default=lambda a:a.tolist()))
