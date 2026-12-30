import numpy as np
class Link:
    def __init__(self,n=4):
        self.a=np.eye(16*n)
        self.b=np.zeros((16*n,16))
    def learn(self,x,c,y):
        v=(c[:,:,None]*x[:,None,:]).reshape(len(x),-1)
        self.a+=v.T@v
        self.b+=v.T@y
    def maps(self,c):
        w=np.linalg.solve(self.a,self.b)
        return (c@w.reshape(c.shape[1],-1)).reshape(-1,16,16)
def back(maps,g):
    for m in reversed(maps):
        g=g@m.transpose(0,2,1)
    return g
def replay(maps,g):
    z=np.eye(16)
    for m in maps:z=z@m
    return g@z.transpose(0,2,1)
def answer(w,j,x):
    return np.take_along_axis(w,j[:,:,None],axis=2)[:,:,0]*np.take_along_axis(x,j,axis=1)
