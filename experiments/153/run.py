from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'151/run.py'))
cluster,block=alg['cluster'],alg['block']
def features(x,end):
    train=x[:end];first=cluster(train,1);second=cluster(train@block(first),16)[first];features={}
    for name,g in [('part',first),('device',second)]:
        W=(g[:,None]==g).astype(float);np.fill_diagonal(W,0);W/=np.maximum(W.sum(0),1);v=x@W
        assert not np.diag(W).any()
        for a in [0,.5,.8,.94,.98]:
            z=np.zeros_like(v)
            for i,row in enumerate(v):z[i]=a*z[i-1]+(1-a)*row
            features[name+str(a)]=z
    features['average']=np.vstack([np.zeros((15,48)),np.lib.stride_tricks.sliding_window_view(v,16,axis=0).mean(2)])
    return features,first,second
def predict(x,feat,names,end,origins,h):
    X=np.stack([feat[k] for k in dict.fromkeys(names)],1);a=np.arange(15,end-16)
    U=X[a];Y=x[a+h];P=U-U.mean(0);Q=Y-Y.mean(0)
    F=np.linalg.solve(np.einsum('tli,tmi->ilm',P,P)+10*np.eye(P.shape[1]),np.einsum('tli,ti->il',P,Q)[:,:,None])[:,:,0]
    offset=Y.mean(0)-np.einsum('li,il->i',U.mean(0),F)
    return np.einsum('tli,il->ti',X[origins],F)+offset,F,offset
def world(seed,rho):
    r=np.random.default_rng(seed);ix=r.permutation(48);device=ix//12;part=ix//4;bundle=ix%4
    def process(n,a):
        z=r.normal(size=(1536,n))
        for j in range(1,len(z)):z[j]=a*z[j-1]+np.sqrt(1-a*a)*z[j]
        return z
    d=process(4,rho)[:,device];p=process(12,.55)[:,part]
    x=d+1.6*p+r.normal(size=d.shape)+2*r.normal(size=(1536,4))[:,bundle]
    feat,_,_=features(x,640);val=np.arange(640,1008);b=np.arange(1039,1520)
    scores={k:[((predict(x,feat,[k],640,val,h)[0]-x[val+h])**2).mean() for h in [1,16]] for k in feat if k!='average'}
    shared=min(scores,key=lambda k:sum(scores[k]));separate=[min(scores,key=lambda k:scores[k][i]) for i in (0,1)]
    feat,first,second=features(x,1024)
    out=dict(rho=rho,scores=scores,shared=shared,separate=separate,part=first,device=second,features={k:v[b[:8]] for k,v in feat.items()})
    for i,h in enumerate([1,16]):
        expect=rho**h*d[b]+1.6*.55**h*p[b];actual=x[b+h]
        models={}
        for k,names in dict(first=['part0'],second=['device0'],average=['average'],shared=[shared],separate=[separate[i]],two=separate).items():
            pred,F,c=predict(x,feat,names,1024,b,h)
            models[k]=dict(mse=((pred-expect)**2).mean(),observed=((pred-actual)**2).mean(),outputs=pred[:8],names=list(dict.fromkeys(names)),weights=F,offset=c)
        out[str(h)]=dict(expected=expect[:8],actual=actual[:8],models=models)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,slow=world(i,.985),fast=world(i,.90)) for i in range(5500,5520)],default=lambda a:a.tolist()))
