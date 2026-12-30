import numpy as np
from pm7.integrated.r656.link import View,tags
def message(y,slot):
    return (np.r_[1,tags[slot]][None,:,None]*np.column_stack([np.ones(8),y])[:,None,:]).reshape(8,25)
def rows(x,t):
    u=t+np.arange(8)
    X=np.stack([np.column_stack([np.ones(8)]+[x[u+l] for l in js]) for js in [(-4,-3,-2,-1),(-2,-1,1,2)]])
    return X,x[u]

class Edge:
    def __init__(self):
        self.S=np.zeros((25,50))
    def add(self,x,y):
        self.S+=x.T@np.column_stack([x,y])
    def weights(self,d=25):
        A=np.linalg.solve(self.S[:d,:d]+np.eye(d),self.S[:d,25:])
        A[:,0]=0;A[0,0]=1
        return A
def transfer(x,late,context,b,base,E,D,P):
    w=E.weights();v=D.weights()
    z=x@w
    sep=(z[:,::5,None]*z[:,None,:5]).reshape(8,25)
    linear=x[:,:5]@E.weights(5)[:,:5]@D.weights(5)[:,1:5]
    pred=np.stack([z@v[:,1:5],sep@v[:,1:5],linear,late@w@v[:,1:5],context@w@v[:,1:5],
                   np.broadcast_to(base,(8,4)),b@v[:,1:5],x@P.weights()[:,1:5]])
    return pred,z

