#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
struct Partition {
    int N;
    const double *cost;
    std::vector<double> dp;
    std::vector<int> chosen;
    Partition(int n, const double* c):N(1<<n),cost(c),dp(5*N,-1),chosen(5*N,0){}
    double solve(int mask, int k) {
        if(k==1) return cost[mask];
        int id=k*N+mask;
        if(dp[id]>=0) return dp[id];
        double best=std::numeric_limits<double>::infinity();
        int freebits=mask&(mask-1);
        for(int remain=freebits;remain;remain=(remain-1)&freebits) {
            if(__builtin_popcount((unsigned)remain)<k-1) continue;
            double v=cost[mask^remain];
            if(v>=best) continue;
            v+=solve(remain,k-1);
            if(v<best){best=v;chosen[id]=remain;}
        }
        return dp[id]=best;
    }
};
extern "C" double partition(int n, const double *cost, int *label) {
    Partition p(n,cost);
    int mask=p.N-1;
    double answer=p.solve(mask,4);
    for(int k=4;k>0;k--){
        int remain=p.chosen[k*p.N+mask];
        for(int i=0;i<n;i++) if((mask^remain)&(1<<i)) label[i]=4-k;
        mask=remain;
    }
    return answer;
}

