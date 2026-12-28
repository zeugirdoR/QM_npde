// Each tile holds live B columns. Group adjacent leaves p before the final Haar step.
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
using namespace std;
constexpr int T=32;
struct alignas(64) Row{double v[T];};
inline void rotate(Row& x,Row& y,double c,double s) {
    #pragma omp simd
    for(int j=0;j<T;j++){
        double a=x.v[j],b=y.v[j];
        x.v[j]=c*a-s*b;y.v[j]=s*a+c*b;
    }
}
static void butterfly(Row *x,int N,bool transpose){
    double c=sqrt(.5),s=transpose?-c:c;
    for(int i=1;i<N;i*=2){
        int t=transpose?N/(2*i):i;
        for(int p=0;p<N;p+=2*t)for(int k=p+(p==0);k<p+t;k++)
            rotate(x[k],x[k+t],c,s);
    }
}
static void haar(Row *x,int N,const double *c,const double *s){
    for(int h=N/2;h;h/=2)for(int k=h;k<N;k+=2*h)
        rotate(x[k-h],x[k],c[2*k],s[2*k]);
}
static void sum(double *out,int D,int i,Row& r, Row& d,Row& e, Row& o, Row& v, Row& z,double c,double s){
    double A=0.,B=0.,C=0.,AB=0.,AC=0.,BC=0.;
    #pragma omp simd reduction(+:A,B,C,AB,AC,BC)
    for(int j=0;j<T;j++){
        double a=c*r.v[j]+s*d.v[j],b=c*e.v[j]+s*o.v[j],h=c*v.v[j]+s*z.v[j];
        A+=a*a;B+=b*b;C+=h*h;
        AB+=a*b;AC+=a*h;BC+=b*h;
    }
    out[i]+=A;out[D+i]+=B;out[2*D+i]+=C;out[3*D+i]+=2*AB;out[4*D+i]+=2*AC;out[5*D+i]+=2*BC;
}
// mode 0 is the joint kernel, mode 1 pinches every incoming address.
// A width-K packed submatrix also supports controlled classical truncations.
extern "C" void coeff(int D,int K,int mode,const double* Z,const double* u,const double* w,
                     const double *c,const double *s,double* out){
    int N=D/2;
    vector<Row> tmp(6*N);
    Row *a=tmp.data(), *d=a+N,*e=d+N,*o=e+N,*v=o+N,*z=v+N;
    for(int base=0;base<K;base+=T){
        int len=min(K-base,T);
        fill(a,e+2*N,Row{});
        for(int k=0;k<D;k++){
            Row* target=k==0?a:(k==1?d:((k&1)?o:e)+k/2);
            if(mode){
                if(k>=base&&k<base+len)target->v[k-base]=k?w[k]:u[0];
            }else if(!k)memcpy(target->v,u+base,sizeof(double)*len);
            else{
                auto src=Z+(size_t)k*K+base;
                #pragma omp simd
                for(int j=0;j<len;j++)target->v[j]=w[k]*src[j];
            }
        }
        for(int i=0;i<N;i++)for(int j=0;j<T;j++){
            v[i].v[j]=-o[i].v[j];z[i].v[j]=e[i].v[j];
        }
        butterfly(v,N,true);butterfly(z,N,false);
        haar(a,N,c,s);haar(e,N,c,s);haar(v,N,c,s);
        for(int p=0;p<N;p++){
            int i=2*p;double x=c[i+1],y=s[i+1];
            sum(out,D,i,  a[p],d[p],e[p],o[p],v[p],z[p],x,-y);
            sum(out,D,i+1,a[p],d[p],e[p],o[p],v[p],z[p],y,x);
        }
    }
}
