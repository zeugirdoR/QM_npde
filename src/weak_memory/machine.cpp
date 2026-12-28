// Exact two-round sampling on one odd path. Raw mode byte = A + 2*B.
#include <complex>
#include <cstdint>
#include <random>
#include <vector>
#include <cmath>
using namespace std;
using Z=complex<double>;
struct RNG{mt19937_64 r; RNG(uint64_t seed):r(seed){} double u(){return (r()>>11)*0x1.0p-53;}};
struct Gate{
 Z ce,se,cg,sg;double e2,g2;
 Gate(double g,double d,double e){
  Z a=polar(1.,-d/2);ce=a*cos(e);se=a*sin(e);cg=conj(a)*cos(g);sg=conj(a)*Z(0.,-sin(g));
  e2=norm(se);g2=norm(sg);
 }
 void act(Z*x) const {
  Z u=x[0],v=x[1],p=x[2],q=x[3];
  x[0]=ce*u-se*q;x[1]=cg*v+sg*p;x[2]=cg*p+sg*v;x[3]=se*u+ce*q;
 }
};
struct Block{Z v[4][4];};
int pick(const double*p,double u){
 return u<p[0]?0:(u<p[0]+p[1]?1:(u<p[0]+p[1]+p[2]?2:3));
}
extern "C" void path(int m,const double*x,double g,double d,double e,int S,int mode,uint64_t seed,double*out,unsigned char*words){
 RNG rng(seed);Gate gate(g,d,e);
 vector<double>pr(m),c(m),s(m);vector<int>a(m),b(m);vector<Block>blocks(m/2);
 for(int arm=0;arm<2;arm++){
  for(int i=0;i<m;i++){
   pr[i]=.5*(1.-sin(x[2*i+arm]));double t=acos(-1.)/4-.5*x[2*i+1-arm];c[i]=cos(t);s[i]=sin(t);
  }
  if(mode==0||mode==2)for(int i=0;i+1<m;i+=2)for(int mask=0;mask<4;mask++){
    Z *v=blocks[i/2].v[mask];
    for(int l=0;l<4;l++){
       int k=l^mask;v[l]=(k&1?s[i]:c[i])*(k&2?s[i+1]:c[i+1]);
    }
    gate.act(v);
  }
  for(int h=0;h<S/2;h++){
   int run=arm*(S/2)+h;
   for(int i=0;i<m;i++)a[i]=rng.u()<pr[i];
   if(mode==0){
     const Z *v=blocks[0].v[a[0]+2*a[1]];
     double p=norm(v[0])+norm(v[2]);int u=b[0]=rng.u()>=p;
     double k=1./sqrt(u?1.-p:p);Z left=v[u]*k,right=v[2+u]*k;
     for(int i=2;i+1<m;i+=2){
       const Z *t=blocks[i/2].v[a[i]+2*a[i+1]];
       Z v0[4]={left*t[0],right*t[0],left*t[1],right*t[1]};
       Z v1[4]={left*t[2],right*t[2],left*t[3],right*t[3]};
       gate.act(v0);gate.act(v1);
       double w[4];for(int j=0;j<4;j++)w[j]=norm(v0[j])+norm(v1[j]);
       int h=pick(w,rng.u());b[i-1]=h&1;b[i]=h>>1;
       double r=1./sqrt(w[h]);left=v0[h]*r;right=v1[h]*r;
     }
     double l=a[m-1]?s[m-1]:c[m-1],r=a[m-1]?c[m-1]:s[m-1];
     Z w[4]={left*l,right*l,left*r,right*r};gate.act(w);
     double p4[4];for(int j=0;j<4;j++)p4[j]=norm(w[j]);
     int last=pick(p4,rng.u());b[m-2]=last&1;b[m-1]=last>>1;
   }else{
     if(mode==2){
      for(int i=0;i+1<m;i+=2){
       const Z *v=blocks[i/2].v[a[i]+2*a[i+1]];
       double p4[4];for(int j=0;j<4;j++)p4[j]=norm(v[j]);
       int h=pick(p4,rng.u());b[i]=h&1;b[i+1]=h>>1;
      }
      b[m-1]=a[m-1]^(rng.u()<s[m-1]*s[m-1]);
     }else for(int i=0;i<m;i++)b[i]=a[i]^(rng.u()<s[i]*s[i]);
     if(mode!=3)for(int t=mode==2?1:0;t<2;t++)for(int i=t;i+1<m;i+=2){
       int flip=rng.u()<(b[i]!=b[i+1]?gate.g2:gate.e2);b[i]^=flip;b[i+1]^=flip;
     }
   }
   for(int i=0;i<m;i++){out[i]+=1-2*b[i];if(words)words[run*m+i]=a[i]+2*b[i];}
  }
 }
 for(int i=0;i<m;i++)out[i]/=S;
}
