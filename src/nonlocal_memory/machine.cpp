// Reference finite-shot simulator of 3 hubs, 9 leaves. The latent hub labels
// sample ONLY the marginal of the leaves. Physical hubs are always recohered.
#include <complex>
#include <cmath>
#include <random>
#include <cstdint>
using namespace std;
using Z=complex<double>;
struct RNG{mt19937_64 e; RNG(uint64_t x):e(x){} double u(){return (e()>>11)*0x1.0p-53;}};
int sg(int t,int r){return 1-2*((t>>r)&1);}
struct Net{
 double g[3][9];Z e[8][9],v[8][9];double c[12],s[12],sn[12],p[12],hub[8];
 Net(const double *matrix){
   for(int a=0;a<3;a++)for(int j=0;j<9;j++)g[a][j]=matrix[9*a+j];
   for(int h=0;h<8;h++)for(int j=0;j<9;j++){
     double f=0;for(int a=0;a<3;a++)if(h>>a&1)f+=g[a][j];e[h][j]=polar(1.,f);
   }
 }
 void prep(const double*x){
   for(int i=0;i<12;i++){s[i]=sin(x[i]/2);c[i]=cos(x[i]/2);p[i]=s[i]*s[i];sn[i]=2*s[i]*c[i];}
   for(int h=0;h<8;h++){hub[h]=1.;for(int a=0;a<3;a++)hub[h]*=(h>>a&1?s:c)[4*a];}
 }
 void exact(double*out){ // mask-cycled pair means in row-major order
   for(int a=0;a<3;a++)for(int b=0;b<3;b++){
     out[a*3+b]=0.;if(a==b)continue;
     double m=0.,amp=sn[4*a]*sn[4*a+2]*sn[4*b+1]*sn[4*b+3];
     if(amp==0)continue;
     Z outside[3];
     for(int r=0;r<3;r++){
       int t=(r==1?a:b);outside[r]=1.;
       for(int d=0;d<3;d++)if(d!=t)outside[r]*=1.+p[4*d+r+1]*(e[1<<a][3*d+r]-1.);
     }
     for(int h=0;h<8;h++)if(!(h>>a&1)){
       double w=hub[h]*hub[h]+hub[h|1<<a]*hub[h|1<<a];
       for(int r=0;r<3;r++){
         int j=(r==1?a:b)*3+r;
         w*=.5*imag(outside[r]*(e[h|1<<a][j]+conj(e[h][j])));
       }
       m+=w;
     }
     out[3*a+b]=m*amp;
   }
 }
 int draw(RNG&r,int mask){
   int hv=0;for(int i=0;i<3;i++)hv|=(r.u()<p[4*i])<<i;
   int word=0;double vals[9];
   for(int j=0;j<9;j++){
     int i=(j/3)*4+j%3+1;
     bool y=r.u()<.5*(1.-sn[i]*real(e[hv][j]));
     word|=y<<i;vals[j]=y?-s[i]:s[i];
   }
   Z u[8];for(int h=0;h<8;h++){
     Z z=hub[h];for(int j=0;j<9;j++)z*=c[(j/3)*4+j%3+1]+vals[j]*(mask>>(j%3)&1?conj(e[h][j]):e[h][j]);
     static const Z sdg[4]={{1,0},{0,-1},{-1,0},{0,1}};
     u[h]=z*sdg[__builtin_popcount(h)];
   }
   for(int st=1;st<8;st*=2)for(int h=0;h<8;h++)if(!(h&st)){Z z=u[h];u[h]+=u[h+st];u[h+st]=z-u[h+st];}
   double f[8],total=0.;for(int h=0;h<8;h++)f[h]=total+=norm(u[h]);
   double t=r.u()*total;int h=0;while(h<7 && f[h]<=t)h++;
   for(int i=0;i<3;i++)word|=((h>>i)&1)<<(4*i);
   return word;
 }
};
extern "C" void run(int blocks,const double*x,const double*matrix,int S,int deph,uint64_t seed,double*out,int*words){
 RNG r(seed);Net net(matrix);
 for(int j=0;j<blocks;j++,out+=9,x+=12){
   net.prep(x);
   if(S==0){net.exact(out);continue;}
   for(int t=0;t<S;t++){
     const int mask=t%8,sign=-sg(mask,0)*sg(mask,1)*sg(mask,2);
     int z=deph==1?int(r.e()&4095):net.draw(r,mask);
     if(deph==2)z^=(r.e()&273);
     if(words)words[j*S+t]=z;
     for(int a=0;a<3;a++)for(int b=0;b<3;b++)if(a!=b)out[3*a+b]+=sign*sg(z,4*a)*sg(z,4*a+2)*sg(z,4*b+1)*sg(z,4*b+3);
   }
   for(int i=0;i<9;i++)out[i]/=S;
 }
}
