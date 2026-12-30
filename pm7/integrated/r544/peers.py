import numpy as np
def observe(state,last,E,frames,ids,sign):
    obs=[]
    for (ref,movie),u,s in zip(frames,ids,sign):
        state=.8*state+s*E[u]
        est=movie+state-ref
        obs.append(s*(est-.8*last));last=est
    return state,last,np.stack(obs)
def signal(observations,ids,template):
    v=template[ids]
    return (observations*v).sum(1)/np.maximum((v*v).sum(1),1e-12)
def study(init,E,bg,ids,sign,conditions):
    state=np.zeros(784);last=state.copy()
    total=init.copy();n=np.ones(8)
    S=np.zeros(8);G=np.zeros((8,8));trace=[]
    for j,mask in enumerate(conditions):
        b=ids[j]
        state,last,z=observe(state,last,E*mask[:,None],bg[(16*j+np.arange(16))%len(bg)],b,sign[j])
        if j<16:
            np.add.at(total,b,z);np.add.at(n,b,1)
            template=total/n[:,None]
        else:
            r=np.bincount(b,signal(z,b,template),minlength=8)/2
            S+=r;G+=np.outer(r,r);trace.append(r)
    cov=G-np.outer(S,S)/len(trace);sd=np.sqrt(np.maximum(cov.diagonal(),1e-12))
    corr=cov/np.outer(sd,sd);np.fill_diagonal(corr,-2)
    return template,corr.argmax(1),state,last,np.array(trace),corr
def decide(template,estimate,ids,values,peers,q):
    left=np.setdiff1d(np.arange(8),ids)
    signs=np.ones(8);signs[ids]=np.where(values<0,-1,1)
    switch=np.stack([signs[peers[0]],np.ones(8),np.full(8,-1 if values.mean()<0 else 1),signs[peers[1]],signs[peers[2]]])
    v=switch[:,left]*(template[left]@q)
    pred=.8*(estimate@q)+np.column_stack([v,-v])
    return pred,((pred-.04)**2).argmin(1),switch
