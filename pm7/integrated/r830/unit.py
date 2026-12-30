from pm7.integrated.r827.unit import fit,np

def inputs(prefix,mid=None):
    f=np.zeros((len(prefix),65))
    f[:,:48]=prefix
    if mid is not None:f[:,48:60]=mid
    f[:,-1]=2
    return f

def batched(F,s,Y):
    # Multiple output version of fit, one solve per selected location.
    out=np.zeros((4,65,Y.shape[1]))
    for j in range(4):
        m=s==j
        if m.any():
            x=F[m]
            out[j]=np.linalg.solve(x.T@x+.01*len(x)*np.eye(65),x.T@Y[m])
    return out

def learn_shared(x,selected,s,y):
    plain=inputs(x)
    observed=inputs(x,selected)
    gain=[];instant=[]
    for i in range(1024,3073,128):
        lower=batched(observed[:i],s[:i],y[:i])
        shadow=batched(plain[:i],s[:i],np.column_stack([y[:i],selected[:i]]))
        if i==3072:break
        b=slice(i,i+128)
        def pred(F,W):return np.einsum('ni,nij->nj',F[b],W[s[b]])
        z=pred(plain,shadow)
        gain.extend(((z[:,:48]-y[b])**2-(pred(observed,lower)-y[b])**2).mean(1))
        instant.extend(((z[:,48:]-selected[b])**2).mean(1))
    active=s[1024:]
    upper=[fit(plain[1024:],active,np.array(label),np.ones(len(active),bool)) for label in [gain,instant]]
    avg=np.array([np.mean(np.array(gain)[active==j]) for j in range(4)])
    return lower,shadow[:,:,:48],upper,avg,np.column_stack([gain,instant])

def choose(x,upper,avg,random):
    values=inputs(x)@upper[0]
    return np.stack([values,np.eye(4)[random],np.broadcast_to(avg,values.shape),np.roll(values,1,axis=1),inputs(x)@upper[1],values],1)

def predict(x,selected,location,lower,shadow):
    n,m=location.shape
    result=[]
    for j in range(m):
        F=inputs(x,None if j==5 else selected[:,j])
        W=shadow if j==5 else lower
        result.append(np.einsum('ni,nij->nj',F,W[location[:,j]]))
    return np.stack(result,1)
