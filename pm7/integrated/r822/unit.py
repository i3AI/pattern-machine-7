from pm7.integrated.r821.unit import *
def second(agent,X,Y,t,q):
    cost=agent.score[0,t]/agent.n[t]
    w=np.exp(-(cost-cost.min())/.05);w/=w.sum()
    slow=agent.predict(t,q)[0][0]
    direct=(np.r_[X.ravel(),Y.ravel()]@agent.W[:,t,:128])[:,None]+q@agent.W[:,t,128:]
    return (w[:,0,None,None]*slow+w[:,1,None,None]*direct).sum(0)
def feedback(a,t,q,v):
    a.t=t
    a.O,a.delta=a.predict(t,q[None])
    a.observe(np.zeros(5,int),np.tile(v,(5,1)))
def product(z):
    return (z[...,0,:,None]*z[...,1,None,:]/4).reshape(*z.shape[:-2],16)
def predictions(agent,data):
    X,Y,s,x,y,t,Q,T,pick,*_=data
    recent=[[] for _ in range(4)];out=[]
    for i,(j,(a,b),q,l) in enumerate(zip(s,t,Q,pick)):
        if i and i%128==0:
            fresh=Actor([dict(X=X[:i],Y=Y[:i],s=s[:i],x=x[:i],y=y[:i],h=np.zeros(16),loss=np.zeros(2),basis=None)])
        left=agent.choose(X[i],Y[i],j,x[i],y[i],a,q[:,0])[0][0]
        right=second(agent,X[i],Y[i],b,q[:,1])
        if i>=128:
            L=fresh.step(X[i],Y[i],j,x[i],y[i],a,q[:,0])[0][0]
            R=fresh.predict(b,q[:,1])
            def empirical(h,u):
                v=np.zeros((4,4));count=np.zeros(4)
                for key,value in recent[h]:
                    v[key]+=value;count[key]+=1
                return (v/np.maximum(1,count[:,None]))[u.argmax(1)]
            out.append(np.stack([np.stack([left,right],1),q,np.stack([empirical(a,q[:,0]),empirical(b,q[:,1])],1),np.stack([L,R],1),T[i]]))
        recent[j]=(recent[j]+list(zip(x[i].argmax(1),y[i])))[-32:]
        for m,h in enumerate([a,b]):
            u=q[l,m];v=T[i,l,m]
            feedback(agent,h,u,v)
            if i>=128:fresh.update(h,u,v)
            recent[h]=(recent[h]+[(u.argmax(),v)])[-32:]
    return np.stack(out)
