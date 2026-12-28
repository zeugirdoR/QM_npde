// A streaming contraction. Pair p is finalized at the exit of odd layer l when input p+l+1 arrives.
// For l = 0,2,... distribute the diagonal phase over odd (cross) and even (within-pair) bonds.
#include <cmath>
#include <random>
#include <complex>
#include <cstdint>
#include <vector>
#include <algorithm>
using C=std::complex<double>;
struct R{double c,s; R(double t=0):c(std::cos(t)),s(std::sin(t)){}};
struct G{
 int m,b,d,perm[16];R e[3][16],o[2][16];
 double amp,u;
 double theta(int i,int r)const{
    return amp*std::exp2(-u*((i/2)/d))*(1.+.35*std::sin((2*r+(i%2))*(i+1.)))*((r%2&&!(i%2))?-1.:1.);
 }
 G(int M,int B,double a,double U,int K,int first):m(M),b(B),d(M/B),amp(a),u(U){
    for(int j=0;j<m;j++){
        perm[j]=(j%d)*b+j/d;
        if(K>2)continue;
        for(int r=0;r<K;r++){
            e[r][j]=R(theta(2*j,first+r)-(r?theta(2*j,first+r-1):0));
            o[r][j]=R(theta(2*j+1,first+r));
        }
        e[K][j]=R(-theta(2*j,first+K-1));
    }
 }
};
template<class T> inline void phase(T& v){
 if constexpr(std::is_same_v<T,double>)v=-v;else v=C(-v.imag(),v.real());
}
template<class T> inline void mix(T* v,int N,int i,R h,bool rev,bool mark){
 int k=1<<i;double c=h.c,s=rev?-h.s:h.s;
 for(int p=0;p<N;p+=4*k){
    T* __restrict x=v+p+2*k;T* __restrict y=v+p+k;
    for(int j=0;j<k;j++){T a=x[j],b=y[j];x[j]=c*a-s*b;y[j]=s*a+c*b;}
    if(mark)for(int j=p+3*k;j<p+4*k;j++)phase(v[j]);
 }
}
template<class T,int K>void run(const G& g,int S,const int* X,const int* Y,int* O,uint64_t seed,const int* forced,double* mass){
 const int m=g.m;std::mt19937_64 rng(seed);
 for(int q=0;q<S;q++){
    alignas(64) T v[1<<(4*K+2)];v[0]=1.;
    double prob=1.;int N=1,out=0;
    for(int t=0;t<m+2*K;t++){
        int start=std::max(0,t-2*K);
        if(t<m){
            int x=((X[q]>>g.perm[t])&1)+2*((Y[q]>>g.perm[t])&1);
            const auto& h=g.e[0][t];double c0=x==0,c1=x==1?h.c:x==2?h.s:0.,c2=x==1?-h.s:x==2?h.c:0.,c3=x==3;
            for(int j=0;j<N;j++){
                auto a=v[j];v[j]=c0*a;v[j+N]=c1*a;v[j+2*N]=c2*a;v[j+3*N]=c3*a;
            }
            N*=4;
        }
        for(int l=0;l<2*K;l++){
            int p=t-1-l;
            if(p<0||p>=m)continue;
            int r=l/2,i=2*(p-start);
            if(p+1<m)mix(v,N,i+1,g.o[r][p],l%2,!(l%2));
            if(!(l%2)){
                int k=1<<i;
                for(int j=0;j<N;j+=4*k)for(int w=j+3*k;w<j+4*k;w++)phase(v[w]);
            }else mix(v,N,i,g.e[r+1][p],false,false);
        }
        if(t>=2*K){
            double w[4]={};
            for(int l=0;l<N;l+=4)for(int b=0;b<4;b++)w[b]+=std::norm(v[l+b]);
            int bit=g.perm[start],z=0;
            if(forced)z=((forced[q]>>bit)&1)+2*((forced[q]>>(m+bit))&1);
            else{
                double u=(rng()>>11)*0x1.0p-53*(w[0]+w[1]+w[2]+w[3]);
                while(z<3&&u>=w[z]){u-=w[z];z++;}
                while(z>0&&w[z]==0)z--;
            }
            prob*=w[z];if(!w[z]){prob=0.;break;}
            out|=(z&1)<<bit;out|=(z>>1)<<(m+bit);
            N/=4;
            double f=1/std::sqrt(w[z]);for(int j=0;j<N;j++)v[j]=v[4*j+z]*f;
        }
    }
    O[q]=out;if(mass)mass[q]=prob;
 }
}
extern "C" void stream(int m,int b,double a,double u,int K,int first,int phi,int n,const int* X,const int* Y,int* O,uint64_t seed,const int* forced,double* mass){
 G g(m,b,a,u,K,first);
 if(K==1){
    if(phi==2)run<double,1>(g,n,X,Y,O,seed,forced,mass);else run<C,1>(g,n,X,Y,O,seed,forced,mass);
 }else{
    if(phi==2)run<double,2>(g,n,X,Y,O,seed,forced,mass);else run<C,2>(g,n,X,Y,O,seed,forced,mass);
 }
}
extern "C" void stochastic(int m,int b,double a,double u,int K,int n,const int* X,const int* Y,int* O,uint64_t seed){
 G g(m,b,a,u,K,0);std::mt19937_64 rng(seed);
 struct pair{int x,y;double p;};std::vector<pair> steps;
 for(int r=0;r<K;r++)for(int leg=0;leg<4;leg++)
 for(int i=int(leg==1||leg==2);i<2*m-1;i+=2){
    double h=std::sin(g.theta(i,r));
    steps.push_back({g.perm[(i+1)/2],g.perm[i/2],h*h});
 }
 for(int j=0;j<n;j++){
    int x=X[j],y=Y[j];
    for(auto p:steps)if((((x>>p.x)^(y>>p.y))&1)&&(rng()>>11)*0x1.0p-53<p.p){x^=1<<p.x;y^=1<<p.y;}
    O[j]=x+(y<<m);
 }
}
