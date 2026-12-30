import numpy as np
def train(x,y):
    X=np.column_stack([np.ones(len(x)),x])
    G=np.cumsum(X[:,:,None]*X[:,None,:],axis=0)+np.eye(9)
    C=np.cumsum(X[:,:,None]*y[:,None,:],axis=0)
    return np.linalg.solve(G,C)
def forecast(m,w):
    return (np.column_stack([np.ones(len(m)),m])[:,None]@w)[:,0]
def remote(times,messages,n,lag):
    # Expand event-held forecasts only for scoring.
    origin=times-lag
    good=origin>=0
    def held(at):
        return np.vstack([np.zeros(8),messages])[times.searchsorted(at,side='right')]
    prev=held(origin[good])
    w=train(prev,messages[good])
    events=np.zeros_like(messages)
    events[good]=forecast(messages[good],w)
    mean=messages.cumsum(0)/np.arange(1,len(times)+1)[:,None]
    z=np.stack([events,messages,mean],1)
    return np.concatenate([np.zeros((1,3,8)),z])[times.searchsorted(np.arange(n),side='right')]
def dense(held,y,lag):
    w=train(held[:-lag],y[:-lag])
    return np.vstack([np.zeros((lag,8)),forecast(held[lag:],w)])
