// Exact evolution on maximal disagreement intervals. Little-endian A as the label.
#include <vector>
#include <array>
#include <complex>
#include <random>
#include <algorithm>
#include <cmath>
#include <cstdint>
using Real=double;
using C=std::complex<Real>;
using V=std::vector<Real>;
static inline int low(int a){return __builtin_ctz(a);}
struct Model{
 int m,b,L,mode,phase,D; double a,u;
 std::vector<V> c,s;V f,h;
 // Slot indexed by start and length, boundary occupations and initial word.
 std::vector<std::vector<V>> bank;
 long long entries=0,evolved=0;
 Model(int m,int b,int L,int mode,int phase,double a,double u):
 m(m),b(b),L(L),mode(mode),phase(phase),D(1<<m),a(a),u(u),
 c(L,V(m)),s(L,V(m)),f(m),h(m),bank((m+1)*(m+1)*4){
   for(int j=0;j<m;j++){
     double T=a*std::exp2(-u*(j%b)),prod=1,prev=0,mid=1;
     for(int l=0;l<L;l++){
       double t=T*(1+.35*std::sin(l*(j+1.)));
       c[l][j]=std::cos(t);s[l][j]=std::sin(t);
       double g=std::cos(2*t);prod*=g*g;mid*=std::cos(2*(t-prev));prev=t;
     }
     mid*=std::cos(2*prev);
     h[j]=s[0][j]*s[0][j];
     f[j]=.5*(1.-(mode==1?mid:prod));
     if(mode==3)f[j]=T; // random crossover
     if(mode==4)f[j]=.5*std::pow(std::sin(2*T),2); // mean-matched
   }
 }
 template<class Z> void rotate(Z* w,int n,int j,double co,double si){
    int k=1<<j;
    for(int q=0;q<n;q+=2*k){
       for(int i=q;i<q+k;i++){Z v=w[i],t=w[i+k];w[i]=co*v-si*t;w[i+k]=si*v+co*t;}
    }
 }
 template<class Z> V compute(int first,int r,int left,int right,int z){
    int n=1<<r;
    std::vector<Z> w(n);w[z]=1.;
    std::vector<int> ex(n);
    for(int i=0;i<n;i++)ex[i]=(__builtin_popcount(i&(i>>1))+(left&(i&1))+(right&(i>>(r-1))))*phase&3;
    for(int l=0;l<L;l++){
       for(int j=0;j<r;j++)rotate(w.data(),n,j,c[l][first+j],s[l][first+j]);
       for(int i=0;i<n;i++){
           if constexpr(std::is_same_v<Z,double>){if(ex[i]==2)w[i]=-w[i];}
           else switch(ex[i]){case 1:w[i]=Z(-w[i].imag(),w[i].real());break;case 2:w[i]=-w[i];break;case 3:w[i]=Z(w[i].imag(),-w[i].real());break;}
       }
       for(int j=0;j<r;j++)rotate(w.data(),n,j,c[l][first+j],-s[l][first+j]);
    }
    V law(n);double mass=0;
    for(int i=0;i<n;i++){mass+=std::norm(w[i]);law[i]=mass;}
    law.back()=1.;evolved++;entries+=n;return law;
 }
 const V& run(int x,int start,int len){
    int left=start?((x>>(start-1))&1):0,right=(x>>(start+len))&1,z=(x>>start)&((1<<len)-1);
    auto& slot=bank[4*(start*(m+1)+len)+2*left+right];
    if(slot.empty())slot.resize(1<<len);
    V& val=slot[z];
    if(val.empty())val=phase==2?compute<double>(start,len,left,right,z):compute<C>(start,len,left,right,z);
    return val;
 }
 double flip(int x,int d,int j)const{
    if(mode!=4)return f[j];
    auto occ=[&](int k){if(k<0||k>=m)return 0.;double v=(x>>k)&1;return (d>>k)&1?v+(1.-2*v)*h[k]:v;};
    double p=occ(j-1),q=occ(j+1);
    double re=phase==2?(1-2*p)*(1-2*q):1-p-q;
    return f[j]*(1.-re);
 }
 // Given the input pair, form its probability vector over exactly the possible assignments.
 int conditional(int x,int xp,int* ys,double* ps){
    int d=x^xp;ys[0]=x&xp;ps[0]=1.;int count=1;
    if(mode==5){ // whole-coordinate crossover, independent cuts
      for(int j=0;j<m;j+=b){
         int mask=((1<<b)-1)<<j;if(!(mask&d))continue;
         for(int i=0;i<count;i++){int base=ys[i];ys[count+i]=base|(xp&mask);ys[i]=base|(x&mask);ps[count+i]=ps[i]*a;ps[i]*=1-a;}count*=2;
      }return count;
    }
    while(d){
       int j=low(d),r=mode==0?low(~(d>>j)):1;int size=1<<r;
       if(mode==0){
         const V& v=run(x,j,r);
         for(int t=size-1;t>=0;t--){
            double w=v[t]-(t?v[t-1]:0.);
            for(int i=0;i<count;i++){ys[t*count+i]=ys[i]|(t<<j);ps[t*count+i]=ps[i]*w;}
         }
       }else{
         double p=flip(x,x^xp,j);if((x>>j)&1)p=1-p;
         for(int i=0;i<count;i++){ys[count+i]=ys[i]|(1<<j);ps[count+i]=ps[i]*p;ps[i]*=1-p;}
       }
       count*=size;d^=(size-1)<<j;
    }
    return count;
 }
 void exact(const double* P,double* out,int batch,int sym){
    std::vector<int> ys(D);V ps(D),w(batch);
    for(int x=0;x<D;x++)for(int xp=0;xp<D;xp++){
      int n=conditional(x,xp,ys.data(),ps.data());
      for(int k=0;k<batch;k++)w[k]=P[(long)x*batch+k]*P[(long)xp*batch+k];
      for(int j=0;j<n;j++){
          double s=ps[j]*(sym?.5:1.);if(s==0)continue;
          double* q=out+(long)ys[j]*batch;
          #pragma omp simd
          for(int k=0;k<batch;k++)q[k]+=s*w[k];
          if(sym){
             q=out+(long)(ys[j]^x^xp)*batch;
             #pragma omp simd
             for(int k=0;k<batch;k++)q[k]+=s*w[k];
          }
      }
    }
 }
 void sample(const int* X,const int* Y,int* O,int n,uint64_t seed){
   std::mt19937_64 rng(seed);
   auto uniform=[&](){return (rng()>>11)*0x1.0p-53;};
   for(int i=0;i<n;i++){
      int x=X[i],y=Y[i],d=x^y,o=x;
      if(mode==5){
          for(int j=0;j<m;j+=b)if(uniform()<a)o^=(d&(((1<<b)-1)<<j));
      }else if(mode==0){
          o=x&y;
          while(d){
            int j=low(d),r=low(~(d>>j));const V& v=run(x,j,r);
            int value=std::upper_bound(v.begin(),v.end(),uniform())-v.begin();
            o|=value<<j;d^=((1<<r)-1)<<j;
          }
      }else{
          while(d){int j=low(d);if(uniform()<flip(x,x^y,j))o^=1<<j;d&=d-1;}
      }
      O[i]=o;
   }
 }
};
extern "C" {
 Model* make(int m,int b,int L,int mode,int phase,double a,double u){return new Model(m,b,L,mode,phase,a,u);}
 void discard(Model* p){delete p;}
 void exact(Model* p,const double* X,double* q,int n,int sym){p->exact(X,q,n,sym);}
 void sample(Model* p,const int* x,const int* y,int* z,int n,uint64_t seed){p->sample(x,y,z,n,seed);}
 void conditional(Model* p,int x,int y,double* out){
    std::vector<int> ys(p->D);V ps(p->D);
    int n=p->conditional(x,y,ys.data(),ps.data());for(int j=0;j<n;j++)out[ys[j]]+=ps[j];
 }
 long long stats(Model* p,int flag){return flag?p->entries:p->evolved;}
}
