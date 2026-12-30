from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'128/run.py'))
group,pool,calc=[alg[k] for k in ('group','pool','calc')]
X=np.indices((4,4,4)).reshape(3,-1).T
def pretrain(r,t):
    alias=np.array([np.where(t==k)[0] for k in range(2)])
    keys=list(r.integers(4,size=3));raw=int(np.array(keys)@[16,4,1])
    bits=t[X]@[4,2,1];y=calc(bits,False)
    D=np.zeros((4,4,4));U=np.zeros((8,4));F=np.zeros((64,4));sent=0
    for i in range(2048):
        g=group(np.concatenate(D,1));sent=(sent*2+g[raw%4])%8
        v=alias[y[raw]^(r.random()<.15),r.integers(2)]
        for j in range(min(4,len(keys))):D[j,keys[-1-j],v]+=1
        U[sent,v]+=1;F[raw,v]+=1
        raw=(raw*4+v)%64;keys.append(v)
    g=group(np.concatenate(D,1));u=group(U);f=group(F);code=g[X]@[4,2,1]
    return y,g,u[code],f,dict(inputs=code,four=pool(U,u)[code],flat=pool(F,f),truth=(.15+.7*(y[:,None]==t))/2)
def run(seed):
    r=np.random.default_rng(seed);t=r.permutation([0,0,1,1]);t^=int(t[0])
    y,g,u,f,pre=pretrain(r,t)
    choices=np.array([[0,0,1,1],[0,1,0,1],[0,1,1,0]])
    alt=r.choice(choices[(choices!=t).any(1)])
    sub=np.array([np.unique(np.moveaxis(f.reshape(4,4,4),i,0).reshape(4,16),axis=0,return_inverse=True)[1].reshape(4) for i in range(3)])
    V=np.array([u,f,y,*g[X].T,*t[X].T,*[sub[i,X[:,i]] for i in range(3)],*X.T,np.arange(64)])
    raw=[12,13,14,15]
    menus=dict(upper=[0],flat=[1],lower=[4],raw=raw,flatMenu=[1]+raw,multi=[0,3,4,5]+raw,substitute=[1,9,10,11]+raw,given=[2,6,7,8]+raw)
    out=dict(seed=seed,classes=t,alternative=alt,pre=pre,code=g,sub=sub,features=V)
    draws=100;perm=np.argsort(r.random((draws,64)),axis=1);train=perm[:,:16];test=perm[:,16:]
    action=r.integers(2,size=train.shape);flip=r.random(train.shape)<.10
    idx=np.arange(draws)[:,None];j=np.arange(len(V))[None,:]
    for name,label in [('future',y),('middle',t[X[:,1]]),('detail',alt[X[:,1]])]:
        best=label^r.integers(2,size=(draws,1));target=best[idx,train];reward=(action==target)^flip
        evidence=np.zeros((draws,len(V),64));score=np.zeros((draws,len(V)))
        for i in range(16):
            z=V[:,train[:,i]].T;v=action[:,i,None]^(~reward[:,i,None])
            odds=evidence[idx,j,z];p=1/(1+np.exp(-odds*np.log(9)))
            score-=np.log2(.1+.8*np.where(v,p,1-p))
            evidence[idx,j,z]+=2*v-1
        d=dict(train=train[0],test=test[0],action=action[0],reward=reward[0].astype(int),best=best[0],models={})
        for k,m in menus.items():
            select=np.array(m)[score[:,m].argmin(1)]
            z=V[select[:,None],test];p=1/(1+np.exp(-evidence[idx,select[:,None],z]*np.log(9)))
            acc=((p>.5)==best[idx,test]).mean()
            d['models'][k]=dict(accuracy=acc,reward=.1+.8*acc,feature=select[0],outputs=p[0],usage=np.bincount(select,minlength=len(V)))
        d['ceiling']=[sum(max(np.bincount(label[v==i],minlength=2)) for i in np.unique(v))/64 for v in V]
        out[name]=d
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(3300,3320)],default=lambda a:a.tolist()))
