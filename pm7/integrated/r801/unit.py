from pm7.integrated.r800.unit import *

def candidates(u,counts,k):
    z=u.frame.z
    a,b=np.unravel_index(((z[:,None]-z)**2).sum(2).argmax(),(64,64))
    c=np.abs((z-z[a])@np.array([z[b,1]-z[a,1],z[a,0]-z[b,0]])).argmax()
    probes=u.frame.x[[a,b,c]]
    groups={};freq={};maps={}
    for i in np.flatnonzero(counts):
        l,h=divmod(i,13)
        if u.gate[[l,h]].any():continue
        T=u.frame.T[h]@u.frame.T[l]
        key=tuple(np.rint((probes@T)[:,:2].ravel()/(.02*np.sqrt(u.frame.radius2))).astype(int))
        groups.setdefault(key,[]).append(i);freq[i]=counts[i];maps[i]=T
    pool=sorted(groups.values(),key=lambda g:-sum(freq[i] for i in g))[:32]
    effect={i:g[0] for g in pool for i in g}
    literal=sorted(freq,key=lambda i:-freq[i])
    rand=np.random.default_rng([801,k,3]).permutation(literal)
    caches=[effect]+[{i:i for i in keys} for keys in [literal[:32],rand[:32],literal,[]]]
    return maps,caches,len(groups)

def diverse(loss,y,width,scale):
    rows=np.arange(len(y))
    codes=np.rint(np.nan_to_num(y,nan=1e4).reshape(len(y),len(y[0]),-1)/(.01*scale))
    tmp=loss.copy();out=[]
    for _ in range(width):
        j=tmp.argmin(1);ok=np.isfinite(tmp[rows,j])
        out.append(np.where(ok,j,-1))
        tmp[(codes==codes[rows,j][:,None]).all(2)]=np.inf
    return np.stack(out,1)

def solve(u,A,f,t,maps,cache):
    eng=Planner(u,'Search')
    N=len(A);ix=np.arange(N)[:,None];Y=eng.z[f][:,None];valid=np.ones((N,1),bool)
    route=np.empty((N,1,0),int);work=np.zeros(N,int);hits=work.copy()
    paired=cache is not None
    if paired:
        lookup=np.array([cache.get(i,-1) for i in range(169)])
        T=np.zeros((169,3,3))
        for i,M in maps.items():T[i]=M
    for j in range(7,-1,-2 if paired else -1):
        if paired:
            opts=np.stack([A[:,j-1].repeat(3,1),np.tile(A[:,j],(1,3))],2)
            address=lookup[opts[:,:,0]*13+opts[:,:,1]]
            price=9+(address<0).sum(1)
            valid&=(np.arange(valid.shape[1])[None]+1)*price[:,None]<=39
        else:opts=A[:,j,:,None]
        n=opts.shape[1];parents=valid.shape[1]
        selected=valid.repeat(n,1)
        a=np.tile(opts,(1,parents,1))
        y=np.repeat(Y,n,1);path=np.concatenate([a,route.repeat(n,1)],2)
        if paired:
            g=np.tile(address,(1,parents))
            hit=selected&(g>=0);miss=selected&~hit
            y[hit]=(np.concatenate([y[hit],np.ones((hit.sum(),2,1))],2)@T[g[hit]])[:,:,:2]
            for h in [1,0]:y[miss]=eng.step(y[miss],a[:,:,h][miss])
            hits+=hit.sum(1);work+=hit.sum(1)+2*miss.sum(1)
        else:
            y[selected]=eng.step(y[selected],a[:,:,0][selected]);work+=selected.sum(1)
        dist=np.linalg.norm(y-eng.z[t][:,None],axis=-1)/(7*eng.scale)
        loss=np.where(selected,np.nan_to_num(dist,nan=1.).clip(0,1).mean(2),np.inf)
        keep=diverse(loss,y,4 if paired else 8,eng.scale)
        valid=keep>=0;Y=y[ix,keep];route=path[ix,keep]
    return route[:,0],loss.min(1),work,hits
