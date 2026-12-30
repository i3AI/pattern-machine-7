from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'288/run.py'))
cost=np.array([0]+[2,4,4,4,4]*4)
def stop(Y):
    p=Y.mean(0);risk=np.minimum(p,1-p)*40
    return np.where(risk>=10,-1,(p>.5).astype(int)),np.minimum(risk,10).sum()
def tree(X,Y,method):
    pred,c=stop(Y);leaf=(pred,None,{},c,1)
    if not c:return leaf
    counts=np.zeros((21,4));sums=np.zeros((21,4,Y.shape[1]))
    for v in range(4):
        W=(X==v).astype(float).T;counts[:,v]=W.sum(1);sums[:,v]=W@Y
    w=counts/len(Y)
    if method=='goal':
        gain=((sums/np.maximum(counts[:,:,None],1)-Y.mean(0))**2*w[:,:,None]).sum((1,2))
    else:gain=-(w*np.log2(np.maximum(w,1e-90))).sum(1)
    scores=gain[1:]/cost[1:];j=scores.argmax()+1
    if scores[j-1]<1e-12:return leaf
    kids={v:tree(X[X[:,j]==v],Y[X[:,j]==v],method) for v in np.flatnonzero(counts[j])}
    value=cost[j]+sum(w[j,v]*t[3] for v,t in kids.items())
    if value>=c:return leaf
    return pred,j,kids,value,1+sum(t[4] for t in kids.values())
def evaluate(X,Y,tr,te,method):
    n=Y.shape[1];ask=np.full(n,-1);trees={};mem={};nodes=0
    keys={'free':[0],'neighbors':[0,1,6,11,16],'full':list(range(21))}
    steps={'free':0,'neighbors':8,'full':40,'goal':40,'identity':40,'inspect':0}
    if method in keys:
        tuples=[tuple(x[keys[method]]) for x in X];groups={}
        for t in tr:groups.setdefault(tuples[t],[]).append(t)
        mem={k:stop(Y[v])[0] for k,v in groups.items()};nodes=len(mem)
    elif method!='inspect':
        for v in np.unique(X[tr,0]):
            idx=tr[X[tr,0]==v];trees[v]=tree(X[idx],Y[idx],method);nodes+=trees[v][4]
    preds=[];moves=[];examples=[]
    for i,x in enumerate(X):
        p=ask;travel=0;trace=[]
        if method in keys:
            p=mem.get(tuples[i],ask);travel=steps[method];trace=keys[method][1:]
        elif method!='inspect':
            t=trees.get(x[0])
            while t is not None:
                if t[1] is None:p=t[0];break
                j=t[1];trace.append(j);travel+=cost[j];t=t[2].get(x[j])
        preds.append(np.where(p<0,Y[i],p));moves.append(travel+10*(p<0).sum())
        examples.append(dict(path=trace,decision=p,pred=preds[-1],moves=moves[-1]))
    err=(np.array(preds)[te]!=Y[te]).sum(1).mean();travel=np.array(moves)[te].mean()
    loss=travel+40*err;training=0 if method=='inspect' else len(tr)*(10*n+steps[method])
    return dict(nodes=nodes,training=training,travel=travel,errors=err,loss=loss,short=loss+training/2048,long=loss+training/100000,examples=[examples[t] for t in te[:6]])
def run(seed,mode):
    rng=np.random.default_rng(seed);perm=rng.permutation(4);Z=np.arange(256)
    M=np.array([[base['base']['physical'](np.array([j]),i,mode,perm)[1] for j in range(4)] for i in Z])
    old=rng.integers(2,size=16)[(Z//16%4)*4+Z%4];new=rng.integers(2,size=256)
    _,X,_=base['hierarchy'](old*2+new,M)
    T=M.copy()
    for _ in range(4):T=M[T,np.arange(4)]
    assert all(len(set(row))==4 for row in T)
    assert all(not set(T[i]).intersection(M[M[i]].flatten()) for i in Z)
    tr=rng.integers(256,size=1024);te=rng.integers(256,size=2048)
    out=dict(obs=X[te[:6]],target=new[T[te[:6]]])
    for name,n in [('single',1),('four',4)]:
        m={k:evaluate(X,new[T[:,:n]],tr,te,k) for k in ['goal','identity','free','neighbors','full','inspect']}
        out[name]=dict(models=m,win=all(m['goal']['short']<=.9*m[k]['short'] for k in ['inspect','neighbors']),choice=all(m['goal']['long']<=.9*m[k]['long'] for k in ['identity','full']))
    return out
if __name__=='__main__':
    rows=[dict(seed=i,ordinary=run(i,0),flip=run(i,2),both=run(i,3)) for i in range(28900,28920)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
