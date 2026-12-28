#include <cmath>
#include <vector>
#include <algorithm>
// Weighted Haar tree. k identifies the wavelet on the block with midpoint k.
static void walsh(double* x,int D) {
    for(int j=1;j<D;j*=2)for(int p=0;p<D;p+=2*j)for(int k=p;k<p+j;k++) {
        double a=x[k],b=x[k+j]; x[k]=a+b; x[k+j]=a-b;
    }
}
struct Tree {
    const double *C,*S,*w,*g,*f;
    double *Q,*M;
    int ids[32]; double coeff[32][32];
    // mean is the reference-weighted first moment, v is the second moment.
    void walk(int p,int len,int depth,double mean,double v) {
        if(len==1){Q[p]=v;M[p]=mean;return;}
        int half=len/2,k=p+half;
        double c=C[k],s=S[k],t=w[k],h=t*g[k],cov=0.;
        for(int i=0;i<depth;i++)cov+=coeff[depth][i]*f[k^ids[i]];
        double z=2.*c*s*cov*t;
        ids[depth]=k;
        for(int i=0;i<depth;i++)coeff[depth+1][i]=c*coeff[depth][i];
        coeff[depth+1][depth]=-s*t;
        walk(p,half,depth+1,c*mean-s*h,c*c*v+s*s*t*t-z);
        for(int i=0;i<depth;i++)coeff[depth+1][i]=s*coeff[depth][i];
        coeff[depth+1][depth]=c*t;
        walk(k,half,depth+1,s*mean+c*h,s*s*v+c*c*t*t+z);
    }
};
extern "C" void marginal(int D,int N,const double* C,const double* S,const double* W,
                         const double* A,const double* Xi,double* Q,double* M) {
    std::vector<double> g(D),f(D);
    for(int i=0;i<N;i++){
        for(int j=0;j<D;j++){g[j]=A[j]*Xi[j];f[j]=Xi[j]*Xi[j];}
        walsh(g.data(),D);walsh(f.data(),D);
        Tree T{C,S,W,g.data(),f.data(),Q,M};
        T.walk(0,D,0,0.,0.);
        W+=D;A+=D;Xi+=D;Q+=D;M+=D;
    }
}
extern "C" void launch(int D,int E,int L,const double* r,const double* b,const double* U,const double* angle,double* v,double* w) {
    std::copy(b,b+D,v);std::fill(w,w+D,0.);
    for(int l=0;l<L;l++)for(int k=0;k<E;k++) {
        const double* u=U+k*D;double x=0.,y=0.;
        for(int i=0;i<D;i++){x+=v[i]*u[i];y+=w[i]*u[i];}
        double c=std::cos(angle[k])-1.,s=std::sin(angle[k]);
        double a=c*x-s*y,d=s*x+c*y;
        for(int i=0;i<D;i++){v[i]+=a*u[i];w[i]+=d*u[i];}
    }
}
