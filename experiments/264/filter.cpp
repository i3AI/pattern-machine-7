#include <vector>
#include <algorithm>
extern "C" int track(int n,int L,int N,int mode,int *obs,int *a,int *truth,double *C,double *belief,double *loss){
 std::vector<double> total(2*n,0),q(n);
 for(int i=0;i<2*n;i++)for(int j=0;j<n;j++)total[i]+=C[i*n+j];
 int miss=0;
 std::fill(belief,belief+4,0.25);
 for(int t=0;t<N;t++){
    int *x=obs+4*t,*y=x+4;
    double *u=belief+4*t,*v=u+4;
    bool train=t<L && mode<3;
    if(train){
      std::fill(q.begin(),q.end(),0.);
      for(int i=0;i<4;i++){
        int r=2*x[i]+a[t];double w=u[i]/total[r];
        for(int j=0;j<n;j++)q[j]+=w*C[r*n+j];
      }
      double l=1-2*q[truth[t+1]];for(double p:q)l+=p*p;loss[t]=l;
    }
    double mass=0,h[16];int best=0;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
      int r=x[i]*2+a[t],k=i*4+j;
      h[k]=u[i]*C[r*n+y[j]]/total[r];mass+=h[k];
      if(h[k]>h[best])best=k;
    }
    if(mass<=0){miss++;mass=16;std::fill(h,h+16,1.);}
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
      int r=2*x[i]+a[t],k=i*4+j;
      double p=train && mode==1 ? double(k==best):h[k]/mass;
      v[j]+=p;
      if(train){
        double inc=mode==2?1./16:p;
        C[r*n+y[j]]+=inc;total[r]+=inc;
      }
    }
 }
 return miss;
}
