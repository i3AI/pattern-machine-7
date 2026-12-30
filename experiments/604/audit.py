from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
old=json.load(open(here.parent/'603'/'results.json'))
for k,row in enumerate(rows):
    z=src.world(k)[0];ids=np.repeat(np.array(old[k]['history'])[:48,3],12,axis=0)
    W=[]
    for j in range(3):
        a=z[:576][ids==j];b=z[1:577][ids==j]
        W.append(np.linalg.lstsq(np.vstack((a,np.eye(8))),np.vstack((b,np.zeros((8,8)))),rcond=None)[0])
    W=np.array(W);eq(W,bank(k))
    for m in (0,1):
        x,tag,o,q=data(k,m)
        L=np.stack([x[:-1]@w for w in W],2)
        h=np.sum((L-x[1:,:,None])**2,axis=-1).argmin(2)
        def context(a):
            starts=np.maximum.accumulate(np.where(np.r_[True,a[1:]!=a[:-1]],np.arange(len(a)),0))
            prev=a[(starts-1).clip(0)]
            age=(np.arange(len(a))-starts).clip(0,15)
            four=a+3*np.roll(a,1)+9*np.roll(a,2)+27*np.roll(a,3)
            return np.array([a,a*16+age,(3*prev+a)*16+age,four])
        keys=np.stack([context(a) for a in h.T],2).transpose(1,0,2)
        if not m:
            for a in tag.T:
                ind=np.where(np.diff(a)!=0)[0]+1
                eq(np.diff(ind),np.where((a[ind[:-1]]-a[ind[:-1]-1])%3==1,4,12))
        C=np.ones((4,144,3));log=np.zeros(4);values=[];d=np.arange(4)[:,None];sites=np.arange(8)
        for t in range(4,2048):
            u=keys[t-1];p=C[d,u];p/=p.sum(-1,keepdims=True)
            w=np.exp(log-log.max());w/=w.sum()
            b=np.average(p,axis=0,weights=w)
            if t>=1024:
                prev=tag[t-1];change=tag[t]!=prev
                rate=.125 if m else change[:,None].astype(float)
                oracle=np.eye(3)[prev]*(1-rate)+(1-np.eye(3)[prev])*rate/2
                probs=np.array([b,*p,np.ones_like(b)/3,np.eye(3)[b.argmax(1)],oracle])
                pred=(probs[...,None,:]@L[t])[:,:,0]
                pick=(q[t]@pred[...,None])[...,0].argmax(-1)
                true=(q[t]@x[t+1,...,None])[...,0]
                v=np.stack([((pred-x[t+1])**2).mean(2),true.max(1)-true[sites,pick]],1).transpose(2,1,0)
                values.append(v)
                eq(w,row['weights'][m][t-1024])
                for e in row['samples'][6*m:6*m+6]:
                    if e['t']==t:
                        i=e['site']
                        for key,val in dict(x=x[t,i],target=x[t+1,i],prob=probs[:,i],pred=pred[:,i],pick=pick[:,i],true=true[i],context=u[:,i],weights=w,actual=tag[t,i],options=L[t,i]).items():eq(e[key],val)
            log=.99*log+np.log(p[d,sites,h[t]]).mean(1)
            np.add.at(C,(d,u,h[t]),3)
        v=np.array(values);eq(v.mean(1),row['loss'][m]);change=tag[1024:]!=tag[1023:-1]
        eq(change.sum(),row['counts'][m])
        for l,mask in enumerate([np.ones_like(change),change,~change]):
            eq(v[mask].mean(0),row['cost'][m*3+l])
            for j,val in enumerate([-np.arange(mask.size).reshape(mask.shape),v[:,:,0,0]-v[:,:,0,7]]):
                t,i=np.unravel_index(np.where(mask,val,-np.inf).argmax(),mask.shape)
                e=row['samples'][6*m+2*l+j];eq([t+1024,i],[e['t'],e['site']])
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([604,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,3,7)):
    for j in range(6):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
