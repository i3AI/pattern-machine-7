from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'193/run.py'))
def ask(k,m,y):
    av=list(range(12));seen={};picked=[];bad=False
    for _ in range(8):
        i=av[0] if k in ['fine','random'] or (bad and k=='probe') else (min if k=='cover' else max)(av,key=lambda j:len(seen.get(m[j],[])))
        av.remove(i);picked.append(i);l=seen.setdefault(m[i],[])
        if l and l[0]!=y[i]:bad=True
        l.append(y[i])
    return picked+av
def run(seed):
    out,P,freq,true,r,S,encode,one,up=a['train'](seed)
    family=r.permutation(np.repeat([0,1],128));g=r.integers(2,size=(12,256));g[:,family==1]=g[np.arange(12)%4][:,family==1]
    ix=np.stack([r.permutation(12) for _ in family]);t=np.arange(256)[:,None]
    x=S[6*ix+r.integers(6,size=ix.shape)]+r.normal(0,.25,(*ix.shape,80))
    menu=one[encode(x)];y=g.T[t,ix];goal=np.repeat(g,6,axis=0)
    ids=np.r_[np.where(family==1)[0][:4],np.where(family==0)[0][:8]]
    out.update(goals=g[:,ids].T,family=family[ids])
    for k in ['fine','random','cover','repeat','probe']:
        order=np.array([ask(k,m,v) for m,v in zip(up[menu],y)])
        support=ix[t,order[:,:8]];held=ix[t,order[:,8:]];labels=g.T[t,support];codes=menu[t,order[:,:8]]
        fine,ef=a['fit'](codes,labels,len(P));coarse,ec=a['fit'](up[codes],labels,up.max()+1)
        use=(ec>ef)&(k!='fine');reward=np.where(use,coarse[up],fine)
        reg,q,opt=a['plan'](P,freq,true,goal,reward)
        err=((freq[::6]@reward-g).T[t,held]**2).mean(1)
        out['models'][k]=dict(regret=reg.mean(),stock=reg[family==1].mean(),exact=reg[family==0].mean(),error=err.mean(),miss=use[family==0].mean(),reward=reward[:,ids].T,q=q[:,:,ids].transpose(2,0,1),support=support[ids],labels=labels[ids],use=use[ids])
    out['optimal']=opt[::6,:,ids].transpose(2,0,1)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(9600,9620)],default=lambda x:x.tolist(),allow_nan=False))
