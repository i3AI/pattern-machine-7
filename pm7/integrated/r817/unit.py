from pm7.integrated.r816.unit import *
def response(actor,X,Y,s,x,y,t,q,mode):
    if not actor.ready:return np.zeros((4,4))
    h=actor.h.copy()
    if mode=='clear':actor.h*=0
    if mode=='wrong':
        m=((halves(X,Y).mean(1)-actor.a[:4])*actor.d[:4]).sum(1)/actor.scale[:4]
        m=np.roll(m,1)
        actor.v=m@actor.A;actor.u=actor.D.reshape(4,4)*m[:,None]
        actor.h*=.9;actor.update(s,x,y)
        out=actor.predict(t,q) if actor.choice==0 else features(X,Y,q)@actor.W[t]
    else:out=actor.step(X,Y,s,x,y,t,q)[0][actor.choice]
    actor.h=h
    return out
