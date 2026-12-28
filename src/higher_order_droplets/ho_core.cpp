// Reuse the previous loading, rotations and upper-register readout.
#include "il_core.cpp"
template<bool prob> static inline void ho_gate(double* x, int D,int code,int i,double theta){
    int bit=1<<i;
    int a=code==1?bit:(bit*2==D?1:bit*2),flip=code==1?0:a;
    double c=cos(theta),s=sin(theta);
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
template<bool prob> static void apply_path(int D,int n,const int* code,const double* t,const double* c,const double* s,const double* x,double* z,double* q){
    size_t N=size_t(D)*D;
    if(prob){for(size_t k=0;k<N;k++)z[k]=x[k]*x[k];}
    else memcpy(z,x,N*sizeof(double));
    int m=__builtin_ctz((unsigned)D);
    for(int k=0;k<n;k++) if(t[k]!=0){
        for(int i=0;i<m;i++) ho_gate<prob>(z,D,abs(code[k]),code[k]<0?m-i-1:i,t[k]);
    }
    final_A<prob>(D,c,s,z,q);
}
extern "C" void path(int D,int n,int prob,const int* code,const double* t,const double* c,const double* s,const double* x,double* z,double* q){
    if(prob)apply_path<true>(D,n,code,t,c,s,x,z,q);else apply_path<false>(D,n,code,t,c,s,x,z,q);
}
extern "C" void haar(int D,const double* c,const double* s,double* z,double* q){
    final_A<false>(D,c,s,z,q);
}
// J x, and optionally coefficient of t^2 from the product of gates.
// p accumulates the terms from earlier generators. q gets J_i p - Pi_i x/2.
extern "C" void jet(int D,int second,int two,const double* x,double* p,double* q){
    memset(p,0,size_t(D)*D*sizeof(double));
    if(two)memset(q,0,size_t(D)*D*sizeof(double));
    for (int bit=1;bit<D;bit*=2) {
        int a=second?(bit*2==D?1:bit*2):bit,flip=second?a:0;
        for(int i=0;i<D;i++)if(!(i&a)){
            size_t l=size_t(i)*D,h=l+size_t(a)*D;
            for(int j=0;j<D;j+=2*bit){
                for(int r=j;r<j+bit;r++){
                    size_t u=l+r+bit,v=h+(r^flip);
                    if(two){q[u]-=p[v]+.5*x[u];q[v]+=p[u]-.5*x[v];}
                    p[u]-=x[v];p[v]+=x[u];
                }
            }
        }
    }
}
// Sum the double commutator over adjacent two-site supports.
// The 16 x 16 table is stored as at most 16 signed XOR transitions per input.
extern "C" void localK(int D,const int* masks,const double* coeff,const double* x,double* z){
    size_t N=size_t(D)*D;memset(z,0,N*sizeof(double));
    for(int b=1;b<D;b*=2){
        int a=(b*2==D?1:2*b),f[16];
        for(int k=0;k<16;k++) f[k]=((k&1)?b*D:0)+((k&2)?b:0)+((k&4)?a*D:0)+((k&8)?a:0);
        for(int i=0;i<D;i++){
            int ax=((i&b)?1:0)+((i&a)?4:0);
            for(int j=0;j<D;j++){
                int label=ax+((j&b)?2:0)+((j&a)?8:0);
                size_t y=size_t(i)*D+j;
                double v=0.;
                for(int k=16*label;k<16*label+16 && masks[k]>=0;k++)
                    v+=coeff[k]*x[y^f[masks[k]]];
                z[y]+=v;
            }
        }
    }
}
