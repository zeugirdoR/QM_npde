// Ordered chain. State bit i is the occupation of physical chain site i.
// A column is one computational basis input. Only configurations with equal total charge mix.
#include <vector>
#include <array>
#include <random>
#include <cmath>
#include <algorithm>
#include <complex>
#include <cstdint>
using V=std::vector<double>;
struct Step {int i,l; double c,s;};
struct Geometry{
 int m,b,d,L;
 std::vector<Step> steps;
 std::vector<int> perm;
 Geometry(int M,int B,int l,double a,double k,double u):m(M),b(B),d(M/B),L(l),perm(m){
  for(int j=0;j<m;j++)perm[j]=b*(j%d)+j/d;
  int r=L<0?-L-1:0; if(L<0)L=2;
  for(int t=0;t<L;t++)for(int i=t%2;i+1<2*m;i+=2){
    double angle=a*(t%2?k:1.)*std::exp2(-u*((i/2)/d))*(1.+.35*std::sin((2*r+t)*(i+1.)));
    if((r%2)&&!(i%2))angle=-angle;
    steps.push_back({i,t,std::cos(angle),std::sin(angle)});
  }
 }
};
void mix(double* __restrict x,double* __restrict y,int n,double c,double s,bool markov){
 if(markov){
   double w=s*s;
   #pragma omp simd
   for(int t=0;t<n;t++){double diff=w*(y[t]-x[t]);x[t]+=diff;y[t]-=diff;}
 }else{
   #pragma omp simd
   for(int t=0;t<n;t++){double xx=x[t],yy=y[t];x[t]=c*xx-s*yy;y[t]=s*xx+c*yy;}
 }
}
extern "C" void process(int m,int b,int L,double a,double k,double u,int n,const int* labels,double* M,int backward,int stochastic){
 Geometry g(m,b,L,a,k,u);
 // For each edge, list row indices in the (01,10) order of the physical sites.
 std::vector<int> index(1<<(2*m));
 for(int z=0;z<n;z++)index[labels[z]]=z;
 std::vector<std::vector<std::pair<int,int>>> pairs(2*m);
 for(int i=0;i<2*m-1;i++)for(int z=0;z<n;z++)
    if(((labels[z]>>i)&3)==2)pairs[i].push_back({z,index[labels[z]^(3<<i)]});
 constexpr int width=32;
 #pragma omp parallel for schedule(static) if(n>1000)
 for(int left=0;left<n;left+=width){
    V temp(n*width);
    int w=std::min(n-left,width);
    for(int i=0;i<n;i++)std::copy_n(M+i*n+left,w,temp.data()+i*w);
    for(int t=0;t<(int)g.steps.size();t++){
        auto& h=g.steps[backward?g.steps.size()-1-t:t];
        if(h.s==0 && stochastic!=2)continue;
        double ss=stochastic==2?std::sqrt((h.i%2?k:a)*std::exp2(-u*((h.i/2)/g.d))):h.s;
        for(auto& row:pairs[h.i])mix(&temp[row.first*w],&temp[row.second*w],w,h.c,backward?-ss:ss,stochastic);
    }
    for(int i=0;i<n;i++)std::copy_n(temp.data()+i*w,w,M+i*n+left);
 }
}
extern "C" void draws(int m,int b,int L,double a,double k,double u,int mode,int n,const int* X,const int* Y,int* O,uint64_t seed){
 Geometry g(m,b,L,a,k,u);
 std::mt19937_64 r(seed);
 double rate[16];for(int j=0;j<m;j++)rate[j]=a*std::exp2(-u*(j%b));
 if(mode==3) for(auto& step:g.steps)step.c=(step.i%2?k:a)*std::exp2(-u*((step.i/2)/g.d));
 auto uniform=[&](){return (r()>>11)*0x1.0p-53;};
 for(int i=0;i<n;i++){
    int x=X[i],y=Y[i],v=x;
    if(mode==1){ // independent swaps with a resolution-dependent probability
      for(int j=0;j<m;j++)if(((x^y)>>j)&1)if(uniform()<rate[j])v^=1<<j;
    }else if(mode==2){
      for(int j=0;j<m;j+=b)if(uniform()<a)v^=(x^y)&(((1<<b)-1)<<j);
    }else{
      for(int t=0;t<2*(int)g.steps.size();t++){
        auto& step=g.steps[t<g.steps.size()?t:2*g.steps.size()-1-t];
        int left=g.perm[step.i/2],right=g.perm[(step.i+1)/2];
        int j=step.i%2?right:left,h=step.i%2?left:right;
        int z=((v>>j)^(y>>h))&1;
        double p=mode==3?step.c:step.s*step.s;
        if(z && uniform()<p){v^=1<<j;y^=1<<h;}
      }
    }
    O[i]=v;
 }
}
extern "C" void collapse(int n,int D,const int* ix,const double* T,double* output){
 V v(n*D);
 for(int i=0;i<n;i++){
    double* dst=&v[ix[i]*n];
    const double* src=T+i*n;
    for(int j=0;j<n;j++)dst[j]+=src[j];
 }
 for(int i=0;i<n;i++)for(int y=0;y<D;y++)output[i*D+y]=v[y*n+i];
}
extern "C" void lookup(int D,const double* cdf,int n,const int* X,const int* Y,int* O,uint64_t seed){
 std::mt19937_64 r(seed);
 for(int i=0;i<n;i++){
   const double* w=cdf+((long)X[i]+D*Y[i])*D;
   O[i]=std::upper_bound(w,w+D,(r()>>11)*0x1.0p-53)-w;
 }
}
