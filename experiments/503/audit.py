from run import *
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8)
def probs(v):
    z=(1e-8+v)**-8
    return z/z.sum(-1,keepdims=True)
def verify(k,r):
    x,times,edges=world(k)
    for t in times:x[t+1:t+128]=np.nan
    init=x[:512].reshape(8,64,8)
    G=init.transpose(0,2,1)@init
    C=init.transpose(0,2,1)@x[1:513].reshape(8,64,8)
    reg=np.tile(np.linalg.solve(G+np.eye(8),C),(4,1,1,1))
    sg=G.copy();sc=C.copy()
    pooledG=np.zeros((8,8));pooledC=pooledG.copy()
    loss=np.ones((4,8));track=np.ones((4,2))
    A=[];Y=[];rolling=[];num=0
    delta=np.arange(17)[:,None]-np.arange(16)[None,:]
    powers=np.where(delta>0,(15/16)**(delta-1)/16,0)
    for i in range(-1,len(times)):
        start=512 if i<0 else times[i]+128
        stop=times[i+1] if i+1<len(times) else len(x)-1
        if i>=0:
            b=r['probes'][i];t=b['t'];assert t==times[i]
            j=sum(t>=edges);assert b['phase']==(j if t+320<=edges[j] else -1)
            obs=x[start];y=x[start+1];raw=np.einsum('k,abkj->abj',obs,reg)
            f=np.column_stack([np.ones(4),8*probs(loss)])
            pred=[]
            for h in range(4):
                mat=np.vstack([np.eye(9),*[v[h] for v in A]])
                values=np.vstack([np.zeros((9,8)),*[v[h] for v in Y]])
                v=(f[h]@np.linalg.lstsq(mat,values,rcond=None)[0]).clip(min=0)
                pred.append(v/v.sum() if v.sum() else np.full(8,.125))
            loc=np.mean(Y,axis=0) if i else np.full((4,8),.125)
            trust=(track+1e-8)**-4
            alpha=trust[:,0]/trust.sum(1)
            w=np.stack([pred,loc,np.array(pred)*alpha[:,None]+loc*(1-alpha[:,None])],1)
            out=w@raw;err=((out-y)**2).mean(2)
            for key,v in [('x',obs),('y',y),('input',f[:,1:]/8),('raw',raw),('out',out),('weights',w),('cost',err),('alpha',alpha)]:check(v,b[key])
            track=(7*track+err[:,:2])/8
            A.append(f)
        costs=[];credit=np.zeros(8)
        for s in range(start,stop,16):
            a=x[s:min(stop,s+16)];d=x[s+1:s+1+len(a)]
            p=a@reg
            err=((p-d)**2).mean(-1)
            ls=loss[:,:,None]*(15/16)**np.arange(len(a)+1)+err@powers[:len(a)+1,:len(a)].T
            loss=ls[:,:,-1]
            if s==start and i>=0:
                Y.append(probs(err.mean(2)));check(Y[-1],b['target'])
            if start+16<=s<start+192:
                weights=probs(ls[:,:,:-1].transpose(0,2,1))
                costs.append(((np.einsum('htk,hktj->htj',weights,p)-d)**2).mean((1,2)))
            if len(a)!=16:continue
            u=probs(err[1].mean(1));credit+=u
            sg+=np.outer(u,(a.T@a).ravel()).reshape(8,8,8)
            sc+=np.outer(u,(a.T@d).ravel()).reshape(8,8,8)
            pooledG+=a.T@a;pooledC+=a.T@d
            reg[1]=np.linalg.solve(sg+np.eye(8),sc)
            reg[2]=np.linalg.solve(G+pooledG/8+np.eye(8),C+pooledC/8)
            rolling.append((a,d))
            if len(rolling)==4:
                a,d=[np.vstack(t) for t in zip(*rolling)]
                reg[3,num%8]=np.linalg.solve(a.T@a+np.eye(8),a.T@d)
                rolling.clear();num+=1
        if i>=0:
            check(credit,b['credits']);check(credit.sum(),(stop-start)//16)
            if b['phase']!=-1:check(np.mean(costs,0),b['fast'])
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):verify(k,r)
idx=np.random.default_rng([503,2]).integers(0,24,(50000,24))
for z,cut in zip(json.loads((here/'estimates.json').read_text()),[slice(-32,None),slice(8)]):
    v=np.array([[[np.column_stack([p['fast'],p['cost'],p['alpha']]) for p in r['probes'] if p['phase']==j][cut] for j in range(3)] for r in rows]).mean(2)
    check(v.mean(0),z['mean'])
    for j in range(3):
        for h in range(4):
            for name,a,b in [('fast',v[:,j,1,0],v[:,j,h,0]),('slow',v[:,j,h,1],v[:,j,h,2])]:
                d=100*(b-a)/b
                check([d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()],z[name][j][h])
print('audited all fast and feedback fits, hidden frames, credit, losses and statistics')
