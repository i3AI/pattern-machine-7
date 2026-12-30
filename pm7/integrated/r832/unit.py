from pm7.integrated.r831.unit import *

def history(z,delay):
    # z[i] becomes available when observation i+delay arrives.
    c=np.vstack([np.zeros((1,z.shape[1])),z.cumsum(0)])
    j=np.maximum(0,np.arange(len(z))+1-delay)
    return (c[j]-c[np.maximum(0,j-16)])/np.maximum(1,np.minimum(j,16))[:,None]

def ridge(x,y,q):
    mean=x.mean(0);scale=np.maximum(x.std(0),.0001)
    z=(x-mean)/scale
    w=np.linalg.solve(z.T@z+.01*len(z)*np.eye(z.shape[1]),z.T@(y-y.mean(0)))
    return y.mean(0)+(q-mean)/scale@w

def bank(y,perm):
    edges=fixed(12,perm)
    def fit_at(a,b,h):
        l=2 if h==1 else 3
        return train(y,y,a+l-1,b,h,12,edges,l,'fixed')
    x=y[3072:];t=np.arange(3072,len(y))
    def batch(h):
        l=2 if h==1 else 3
        fits=[fit_at(a,a+192,h) for a in range(0,3072,192)]
        z=local(y,edges,[t-i for i in range(l)])
        return np.stack([np.clip((z*w).sum(2)+b,0,1) for _,w,b in fits],1)
    one=batch(1);four=batch(4)
    instant=np.zeros(one.shape[:2]);later=instant.copy()
    instant[:-1]=np.square(one[:-1]-x[1:,None]).mean(2)
    later[:-4]=np.square(four[:-4]-x[4:,None]).mean(2)
    target=later-later.mean(1,keepdims=True)
    short=history(instant,1);recent=history(later,4)
    raw=history(np.column_stack([y,y*y]),0)[3072:]
    score=np.zeros((len(x),5,16));score[:,1]=recent;score[:,2]=short
    live=np.zeros_like(x)
    for i in range(0,len(x),64):
        j=3072+i
        live[i:i+64]=issue(np.pad(y,((0,max(0,j+128-len(y))),(0,0))),j,fit_at(j-512,j,4),3)[:64]
        if not i:continue
        train_ids=slice(max(0,i-4-2048),i-4)
        for h,f in [(0,short),(3,raw)]:
            score[i:i+64,h]=ridge(f[train_ids],target[train_ids],f[i:i+64])
    W=np.exp(-(score-score.min(2,keepdims=True))/.01)
    W/=W.sum(2,keepdims=True)
    P=np.concatenate([W@four,live[:,None]],1)
    return dict(P=P,W=W,one=one,four=four,score=score,target=target,short=short,raw=raw)

