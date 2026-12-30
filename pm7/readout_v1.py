"""Store previous errors in measurement coordinates and choose forecasts per axis."""
import numpy as np
from .recruit_v2 import Bank,fit

class Reader:
    def __init__(self):
        self.bank=Bank(28,8)
        self.errors=np.zeros((1,64,8))
        self.last=np.ones((64,8))
    def predict(self,x,maps):
        joint,_,fast=self.bank.predict(x)
        answers=[];trace=[]
        for axes in maps:
            loss=((self.errors@axes)**2).mean(1)/(((self.last@axes)**2).mean(0)+1e-9)
            alpha=np.exp(-128*(loss-loss.min(0)))
            alpha/=alpha.sum(0)
            pred=np.einsum('ma,mta->ta',alpha,self.bank.pred@axes)@np.linalg.inv(axes)
            answers.append(pred)
            trace.append(dict(weights=alpha,loss=loss))
        return np.stack(answers+[joint,fast]),trace
    def learn(self,x,y):
        self.errors=self.bank.pred-y
        self.last=y.copy()
        result=self.bank.learn(x,y)
        if result[2]:
            proposal=fit(list(self.bank.history)[:2],8)
            self.errors=np.concatenate([self.errors,(x@proposal.w-y)[None]])
