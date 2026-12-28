// Optional accelerator for the reference state-vector propagation, LSB site zero.
#include <complex>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
template<class T> void apply(T* __restrict ptr,int n,int i,double angle,bool pop){
    int h=1<<i;
    double c=std::cos(angle),s=std::sin(angle);
    if(pop){s=s*s;c=1-s;}
    for(int k=0;k<(1<<n);k+=4*h){
        auto *x=ptr+k+2*h; // left empty, right occupied
        auto *y=ptr+k+h;
        if(pop)for(int t=0;t<h;t++){auto a=x[t],b=y[t];x[t]=c*a+s*b;y[t]=s*a+c*b;}
        else for(int t=0;t<h;t++){auto a=x[t],b=y[t];x[t]=c*a-s*b;y[t]=s*a+c*b;}
    }
}
template<class T> void run(int n,int L,const double* a,const T* z,T* psi,bool pop){
    for(int l=0;l<L;l++)for(int i=l%2;i<n-1;i+=2)apply(psi,n,i,a[(n-1)*l+i],pop);
    if(!pop)for(int j=0;j<(1<<n);j++)psi[j]*=z[j];
    for(int l=L-1;l>=0;l--)for(int i=l%2;i<n-1;i+=2)apply(psi,n,i,-a[(n-1)*l+i],pop);
}
extern "C" void step(int n,int L,const double* a,const void* z,void* psi,int mode){
    using C=std::complex<double>;
    if(mode==2)run(n,L,a,(const C*)z,(C*)psi,false);
    else run(n,L,a,(const double*)z,(double*)psi,mode==1);
}
