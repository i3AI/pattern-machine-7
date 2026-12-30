from pm7.integrated.r823.unit import *
def attention(Z,t,T,pick,reward,train,k):
    intercept=classify(*train,np.zeros(16)).item()
    W=(classify(*train,np.eye(16)).ravel()-intercept).reshape(4,4)/4
    rng=np.random.default_rng([824,k])
    goals=np.stack([W,rng.permutation(W.flatten()).reshape(4,4)])
    tie=rng.random((len(t),8))
    banks=[[] for _ in range(4)]
    out=[];indices=[]
    for i,(z,streams,actual,l,y) in enumerate(zip(Z,t,T,pick,reward)):
        a,b=z.transpose(1,0,2)
        grad=np.stack([b@goals.transpose(0,2,1),a@goals],2)
        pred=(grad[:,:,0]*a).sum(2)+intercept
        gap=pred.max(1)[:,None]-pred
        gain=np.zeros((2,4,2));var=np.zeros((4,2))
        for j,h in enumerate(streams):
            if banks[h]:
                e=np.stack(banks[h])
                var[:,j]=np.square(e).mean()
                gain[:,:,j]=np.maximum(0,grad[:,:,j]@(e-e.mean(0)).T-gap[:,:,None]).mean(2)
        def top(v):
            v=v.flatten()
            return np.where(v==v.max(),tie[i],-1).argmax()
        ids=[top(gain[0]),top(var),top(tie[i]),top(gain[1]),8]
        variants=np.tile(pred[0],(9,1))
        variants[np.arange(8),np.arange(8)//2]+=((actual-z)*grad[0]).sum(2).ravel()
        ids.append(y[variants[:8].argmax(1)].argmax())
        out.append(variants[ids]);indices.append(ids)
        for j,h in enumerate(streams):banks[h]=(banks[h]+[actual[l,j]-z[l,j]])[-32:]
    return np.stack(out),np.array(indices)
