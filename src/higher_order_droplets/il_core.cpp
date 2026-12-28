// Joint, unconditioned amplitude or fully dephased propagation. Little endian.
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstring>
using namespace std;
template<bool prob> static inline void mix(double *__restrict x,double *__restrict y,int n,double c,double s){
    const double a=prob?c*c:c,b=prob?s*s:s,d=prob?b:-s;
    #pragma omp simd
    for(int t=0;t<n;t++){
        double u=x[t],v=y[t];x[t]=a*u+d*v;y[t]=b*u+a*v;
    }
}
static void sweep(double* x,int D,bool rev){
    double c=sqrt(.5),s=rev?-c:c;
    for(int t=1;t<D/2;t*=2){
        int h=rev?D/(4*t):t;
        for(int a=0;a<D/2;a+=2*h)for(int v=a+(a==0);v<a+h;v++)
            mix<false>(x+size_t(2*v+1)*D,x+size_t(2*(v+h)+1)*D,D,c,s);
    }
}
extern "C" void prepare(int D,double theta,const double* Z,const double* w,const double* u,double* x){
    memcpy(x,u,D*sizeof(double));
    for(int k=1;k<D;k++){
        double *a=x+size_t(k)*D;const double* b=Z+size_t(k)*D;
        #pragma omp simd
        for(int j=0;j<D;j++)a[j]=b[j]*w[k];
    }
    if(theta==0.)return;
    sweep(x,D,true);
    for(int k=2;k<D;k+=2)mix<false>(x+size_t(k)*D,x+size_t(k+1)*D,D,cos(theta),sin(theta));
    sweep(x,D,false);
}
template<bool prob> static void layer(double* x,int D,bool second,double theta){
    if(!theta)return;
    double c=cos(theta),s=sin(theta);
    for(int bit=1;bit<D;bit*=2){
        int a=second?(bit*2==D?1:bit*2):bit;
        int flip=second?a:0;
        for(int k=0;k<D;k++)if(!(k&a)){
            double *lo=x+size_t(k)*D,*hi=lo+size_t(a)*D;
            if(!flip||flip>bit){
                for(int j=0;j<D;j+=bit*2)mix<prob>(lo+j+bit,hi+(j^flip),bit,c,s);
            }else{
                const double ca=prob?c*c:c,sb=prob?s*s:s,sd=prob?sb:-s;
                #pragma omp simd
                for(int j=0;j<bit;j++){
                    double u=lo[j+bit],v=hi[j^1];lo[j+bit]=ca*u+sd*v;hi[j^1]=sb*u+ca*v;
                }
            }
        }
    }
}
extern "C" void exchange(int D,int prob,int stage,double angle,double* x){
    if(prob)layer<true>(x,D,stage,angle);else layer<false>(x,D,stage,angle);
}
template<bool prob> static void final_A(int D,const double* c,const double* s,double* x,double* out){
    for(int t=D/2;t;t/=2)
        for(int k=t;k<D;k+=2*t)mix<prob>(x+size_t(k-t)*D,x+size_t(k)*D,D,c[k],s[k]);
    for(int k=0;k<D;k++){
        double a=0.;auto v=x+size_t(k)*D;
        #pragma omp simd reduction(+:a)
        for(int j=0;j<D;j++)a+=prob?v[j]:v[j]*v[j];
        out[k]=a;
    }
}
extern "C" void execute(int D,double alpha,double beta,int n,int prob,const double *c,const double *s,
                        const double* in,double* scratch,double* out){
    if(prob){
        #pragma omp simd
        for(size_t k=0;k<size_t(D)*D;k++)scratch[k]=in[k]*in[k];
    }else memcpy(scratch,in,size_t(D)*D*sizeof(double));
    for(int j=0;j<n;j++){
        exchange(D,prob,0,alpha,scratch);
        exchange(D,prob,1,beta,scratch);
    }
    if(prob)final_A<true>(D,c,s,scratch,out);else final_A<false>(D,c,s,scratch,out);
}
