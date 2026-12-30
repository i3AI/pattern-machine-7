from pm7.integrated.r816.unit import *
import copy
def train_block(store,data,index):
    X,Y,S,U,V,t,q,T=data
    actor=Actor(store.fetch(cue(X[0]),None))
    out=[];loss=[]
    for i in range(len(t)):
        O,e=actor.step(X[i],Y[i],S[i],U[i],V[i],t[i],q[i])
        out.append(np.stack([O[actor.choice],*O]));loss.append(e)
        actor.execute(t[i],q[i],T[i],O)
    store.add(dict(X=X,Y=Y,x=U,y=V,s=S,index=index,cue=cue(X),h=actor.h.copy(),
                   loss=np.mean(loss,0),basis=actor.code[1] if actor.ready else None))
    return np.stack(out)
def means(blocks):
    s=np.concatenate([d['s'] for d in blocks]);Y=np.concatenate([d['y'] for d in blocks])
    return np.stack([Y[s==j].mean((0,1)) for j in range(4)])
class Local:
    def __init__(self,models,mu):
        self.units=[[copy.copy(u) for u in models] for _ in range(6)]
        for units in self.units:
            for u in units:u.h=np.zeros(16)
        self.mu=mu;self.score=np.zeros((6,4,2));self.avg=np.zeros((4,2))
    def choose(self,X,Y,s,x,y,t,q,oracle):
        routes=[];out=[];loss=[]
        for j,units in enumerate(self.units):
            all_out=[];e=[]
            for u in units:
                O,L=u.step(X,Y,s,x,y,t,q)
                all_out.append(O[u.choice]);e.append(L[u.choice])
            self.score[j,s]+=e[:2]
            loss.append(e[:2])
            route=[self.score[j,t].argmin(),self.score[j].sum(0).argmin(),self.avg[t].argmin(),2,oracle,0][j]
            routes.append(route);out.append(all_out[route])
        self.avg[s]+=np.mean((y-self.mu[:,s,None,:])**2,axis=(1,2))
        return np.stack(out),np.array(routes),np.array(loss)
    def observe(self,t,q,chosen):
        for j,units in enumerate(self.units):
            for u in units:u.update(t,q[j],chosen[j])
