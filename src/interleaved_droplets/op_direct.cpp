#include "op_core.cpp"
// Single-angle, blocked simulator. Each B tile propagates once.
extern "C" void single(int D,int K,double theta,const double* Z,const double* u,const double* w,
                     const double *c,const double *s,double* out){
    int N=D/2;
    vector<Row> tmp(D);
    Row *e=tmp.data(), *o=e+N;
    double c0=cos(theta),s0=sin(theta);
    for(int base=0;base<K;base+=T){
        int len=min(K-base,T);
        if(len<T) fill(e,e+D,Row{});
        memcpy(e->v,u+base,sizeof(double)*len);
        for(int k=1;k<D;k++){
            Row* target=((k&1)?o:e)+k/2;auto src=Z+(size_t)k*K+base;
            #pragma omp simd
            for(int j=0;j<len;j++)target->v[j]=w[k]*src[j];
        }
        butterfly(o,N,true);
        for(int i=1;i<N;i++)rotate(e[i],o[i],c0,s0);
        butterfly(o,N,false);
        haar(e,N,c,s);
        for(int p=0;p<N;p++){
            int i=2*p;double x=c[i+1],y=s[i+1],l=0.,r=0.;
            #pragma omp simd reduction(+:l,r)
            for(int j=0;j<T;j++){
                double a=x*e[p].v[j]-y*o[p].v[j],b=y*e[p].v[j]+x*o[p].v[j];
                l+=a*a;r+=b*b;
            }
            out[i]+=l;out[i+1]+=r;
        }
    }
}
