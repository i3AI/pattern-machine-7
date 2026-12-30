#include <vector>
#include <algorithm>
extern "C" int track(int n,int L,int N,int mode,int *obs,int *a,int *truth,double *C,double *belief,double *loss){
 std::vector<double> total(2*n,0),q(n);
 for(int i=0;i<2*n;i++)for(int j=0;j<n;j++)total[i]+=C[i*n+j];
 int miss=0;
 double pending[16];
 auto apply=[&](int t,double *p){
   for(int i=0;i<4;i++)for(int j=0;j<4;j++){
     int r=obs[t*4+i]*2+a[t];
     C[r*n+obs[t*4+4+j]]+=p[4*i+j];total[r]+=p[4*i+j];
   }
 };
 std::fill(belief,belief+4,0.25);
 for(int t=0;t<N;t++){
    int *x=obs+4*t,*y=x+4;
    double *u=belief+4*t,*v=u+4;
    bool train=t<L && (mode<3 || mode>=7);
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
    if(train && mode>=7){
      if(t){
        if(mode==8){
          double z=0;
          for(int j=0;j<4;j++){
            int r=x[j]*2+a[t];double l=0;
            for(int k=0;k<4;k++)l+=C[r*n+y[k]]/total[r];
            for(int i=0;i<4;i++){pending[4*i+j]*=l;z+=pending[4*i+j];}
          }
          for(double &p:pending)p/=z;
        }
        apply(t-1,pending);
      }
      for(int i=0;i<16;i++)pending[i]=h[i]/mass;
      if(t==L-1)apply(t,pending);
    }
    if(mass<=0){miss++;mass=16;std::fill(h,h+16,1.);}
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
      int r=2*x[i]+a[t],k=i*4+j;
      double p=train && mode==1 ? double(k==best):h[k]/mass;
      v[j]+=p;
      if(train && mode<3){
        double inc=mode==2?1./16:p;
        C[r*n+y[j]]+=inc;total[r]+=inc;
      }
    }
 }
 return miss;
}
