// n E H^2 for density estimators on mixtures of nearly Gaussian components.
// usage: simulate <density>[:shape] <seed> <reps> n1 n2 ...
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <string>
#include <algorithm>
#include <omp.h>
using namespace std; typedef vector<double> V; const double PI=M_PI;
struct Comp{double w,m,sd,skew; char type;};             // type g: gamma (skew), t: Student (skew = df), n
typedef vector<Comp> Den;
double cpdf(const Comp&c,double x){double z=(x-c.m)/c.sd;
  if(c.type=='n'||(c.type=='g'&&c.skew==0))return exp(-z*z/2)/sqrt(2*PI)/c.sd;
  if(c.type=='g'){double s=fabs(c.skew),a=4/(s*s),u=(c.skew>0?z:-z)*sqrt(a)+a;return u<=0?0:exp((a-1)*log(u)-u-lgamma(a))*sqrt(a)/c.sd;}
  double nu=c.skew,k=sqrt(nu/(nu-2));z*=k;return k/c.sd*exp(lgamma((nu+1)/2)-lgamma(nu/2)-(nu+1)/2*log1p(z*z/nu))/sqrt(nu*PI);}
double cdraw(const Comp&c,mt19937_64&g){normal_distribution<double>N;double z;
  if(c.type=='n'||(c.type=='g'&&c.skew==0))z=N(g);
  else if(c.type=='g'){double a=4/(c.skew*c.skew);gamma_distribution<double>G(a);z=(G(g)-a)/sqrt(a);if(c.skew<0)z=-z;}
  else{student_t_distribution<double>T(c.skew);z=T(g)/sqrt(c.skew/(c.skew-2));}
  return c.m+c.sd*z;}
Den density(string s){
  double k=0; size_t p=s.find(':'); string b=s.substr(0,p); if(p!=string::npos)k=atof(s.c_str()+p+1);
  if(b=="one")return{{1,0,1,k,'g'}};
  if(b=="two4")return{{.5,-2,1,k,'g'},{.5,2,1,k,'g'}};
  if(b=="two3")return{{.5,-1.5,1,k,'g'},{.5,1.5,1,k,'g'}};
  if(b=="two6")return{{.5,-3,1,k,'g'},{.5,3,1,k,'g'}};
  if(b=="mir4")return{{.5,-2,1,-k,'g'},{.5,2,1,k,'g'}};
  if(b=="uneq")return{{.3,-2,.6,k,'g'},{.7,1.5,1,k,'g'}};
  if(b=="three")return{{1/3.,-4,1,k,'g'},{1/3.,0,1,k,'g'},{1/3.,4,1,k,'g'}};
  if(b=="t4")return{{.5,-2,1,k,'t'},{.5,2,1,k,'t'}};
  fprintf(stderr,"unknown density\n");exit(1);}
double nd(double x,double m,double v){return exp(-(x-m)*(x-m)/2/v)/sqrt(2*PI*v);}
double Phi(double x){return .5*erfc(-x/M_SQRT2);}
double iPhi(double lp){ // argument: probability p<=.5, returns z<=0; Newton on log scale
  double p=max(lp,1e-300),t=sqrt(-2*log(p)),z=-(t-(2.515517+.802853*t+.010328*t*t)/(1+1.432788*t+.189269*t*t+.001308*t*t*t));
  for(int i=0;i<3;i++){double F=Phi(z),f=exp(-z*z/2)/sqrt(2*PI);z-=F/f*log(F/p);}return z;}
struct Fit{V w,m,v;double ll;V r;};
Fit em(const V&X,int K,mt19937_64&g){
  int n=X.size();double mu=0,S=0;for(double x:X)mu+=x/n;for(double x:X)S+=(x-mu)*(x-mu)/n;
  Fit best;best.ll=-1e300;V so=X;sort(so.begin(),so.end());double a=1/sqrt((double)n);
  int starts=K==1?1:8;
  auto run=[&](Fit&f,int it,double tol){V&r=f.r;r.assign(n*K,0);double old=-1e300;
    for(int t=0;t<it;t++){double ll=0;V sw(K),sx(K),sxx(K);V c(K),q(K);for(int k=0;k<K;k++){c[k]=f.w[k]/sqrt(2*PI*f.v[k]);q[k]=-.5/f.v[k];}
      for(int i=0;i<n;i++){double T=1e-300;for(int k=0;k<K;k++){double d=X[i]-f.m[k];T+=r[i*K+k]=c[k]*exp(q[k]*d*d);}
        ll+=log(T);for(int k=0;k<K;k++){double z=r[i*K+k]/=T;sw[k]+=z;sx[k]+=z*X[i];}}
      double pen=0;for(int k=0;k<K;k++)pen-=a*(S/f.v[k]+log(f.v[k]/S));f.ll=ll+pen;
      if(fabs(f.ll-old)<tol)break;old=f.ll;
      for(int k=0;k<K;k++){f.w[k]=sw[k]/n;f.m[k]=sx[k]/max(sw[k],1e-9);}
      for(int i=0;i<n;i++)for(int k=0;k<K;k++){double d=X[i]-f.m[k];sxx[k]+=r[i*K+k]*d*d;}
      for(int k=0;k<K;k++)f.v[k]=(sxx[k]+2*a*S)/(sw[k]+2*a);}};
  uniform_real_distribution<double>U;
  for(int s=0;s<starts;s++){Fit f;f.w.assign(K,1./K);f.v.assign(K,K==1?S:S/(K*K)*(s%2?2:1));f.m.resize(K);
    for(int k=0;k<K;k++)f.m[k]=s==0?so[min(n-1,(int)((k+.5)/K*n))]:so[min(n-1,(int)(U(g)*n))];
    run(f,60,1e-3);if(f.ll>best.ll)best=f;}
  run(best,2000,1e-7);
  // log-likelihood without the penalty, for BIC
  double ll=0;for(double x:X){double T=1e-300;for(int k=0;k<K;k++)T+=best.w[k]*nd(x,best.m[k],best.v[k]);ll+=log(T);}best.ll=ll;return best;}
struct Grid{V x;double h;V f,sf;};
double hell(V&p,const Grid&g){double s=0,b=0;int G=p.size();for(int j=0;j<G;j++)s+=p[j];s*=g.h;for(int j=0;j<G;j++)b+=sqrt(max(p[j],0.)/s)*g.sf[j];return max(0.,1-b*g.h);}
V gmm(const Fit&f,const Grid&g){int G=g.x.size();V p(G);for(size_t k=0;k<f.w.size();k++)for(int j=0;j<G;j++)p[j]+=f.w[k]*nd(g.x[j],f.m[k],f.v[k]);return p;}
// Sum_k w_k |psi_k|^2/||psi_k||^2, psi_k = Sum_i r_ik exp(-(x-X_i)^2/(2 v_k e^{i th}))
V label(const Fit&f,const V&X,const Grid&g,double th){int G=g.x.size(),n=X.size(),K=f.w.size();V p(G);
  for(int k=0;k<K;k++){double A=-cos(th)/(2*f.v[k]),B=sin(th)/(2*f.v[k]);V a(G),b(G);double W=0;
    for(int i=0;i<n;i++){double r=f.r[i*K+k];W+=r;if(r<1e-7)continue;double X0=X[i];double*pa=a.data(),*pb=b.data();const double*x=g.x.data();
      if(th==0)for(int j=0;j<G;j++){double d=x[j]-X0;pa[j]+=r*exp(A*d*d);}
      else for(int j=0;j<G;j++){double d=(x[j]-X0)*(x[j]-X0),e=r*exp(A*d);pa[j]+=e*cos(B*d);pb[j]+=e*sin(B*d);}}
    double N=0;for(int j=0;j<G;j++){a[j]=a[j]*a[j]+b[j]*b[j];N+=a[j];}N*=g.h;for(int j=0;j<G;j++)p[j]+=W/n*a[j]/N;}
  return p;}
V scores(const Fit&f,const V&X,const Grid&g){int G=g.x.size(),n=X.size(),K=f.w.size();
  auto Z=[&](double x){double l=0,u=0;for(int k=0;k<K;k++){double s=(x-f.m[k])/sqrt(f.v[k]);l+=f.w[k]*Phi(s);u+=f.w[k]*Phi(-s);}return l<u?iPhi(l):-iPhi(u);};
  V z(G),psi(G),p=gmm(f,g);for(int j=0;j<G;j++)z[j]=Z(g.x[j]);
  for(int i=0;i<n;i++){double t=Z(X[i]);for(int j=0;j<G;j++){double d=z[j]-t;psi[j]+=exp(-d*d/2);}}
  for(int j=0;j<G;j++)p[j]=p[j]<1e-290?0:psi[j]*psi[j]*exp(log(p[j])+z[j]*z[j]/2);return p;}
// Sum_k w_k phi_k (psi_k/(w_k K*phi_k))^a with widths s_k = c v_k; labels on. For c = 1, a = 2 this is label().
void started(const Fit&f,const V&X,const Grid&g,double c,V&p1,V&p2){int G=g.x.size(),n=X.size(),K=f.w.size();p1.assign(G,0);p2.assign(G,0);
  for(int k=0;k<K;k++){double A=-.5/(c*f.v[k]);V a(G);double W=0;for(int i=0;i<n;i++){double r=f.r[i*K+k];W+=r;if(r<1e-7)continue;double x0=X[i];for(int j=0;j<G;j++){double d=g.x[j]-x0;a[j]+=r*exp(A*d*d);}}
    double q=W/sqrt(1+1/c);V u(G),t(G);double N1=0,N2=0;       // K*phi_k = exp(-(x-m)^2/2v(1+c)) sqrt(c/(1+c))
    for(int j=0;j<G;j++){double d=g.x[j]-f.m[k],e=-d*d/(2*f.v[k]);double l=log(max(a[j],1e-300)/q)-e/(1+c);u[j]=a[j]<1e-290?0:exp(e+l);t[j]=a[j]<1e-290?0:exp(e+2*l);N1+=u[j];N2+=t[j];}
    for(int j=0;j<G;j++){p1[j]+=W/n*u[j]/(N1*g.h);p2[j]+=W/n*t[j]/(N2*g.h);}}}
int main(int c,char**v){string name=v[1];Den D=density(name);int K0=D.size();long seed=atol(v[2]);int reps=atoi(v[3]);
  Grid g;double lo=1e9,hi=-1e9;for(auto&q:D){double e=q.type=='t'?14:(q.skew?9:7);lo=min(lo,q.m-e*q.sd);hi=max(hi,q.m+e*q.sd);}
  g.h=.04;for(double x=lo;x<hi;x+=g.h){g.x.push_back(x);double s=0;for(auto&q:D)s+=q.w*cpdf(q,x);g.f.push_back(s);g.sf.push_back(sqrt(s));}
  double tot=0;for(double q:g.f)tot+=q*g.h;for(auto&q:g.sf)q/=sqrt(tot);
  const int B=10;V bw(B);for(int b=0;b<B;b++)bw[b]=.2*pow(1.2,b);
  const char*nm[]={"fitted mixture, true K","squared, labels, real","squared, labels, th=.6","squared, normal scores","fitted mixture, BIC","squared, labels, BIC","ratio, labels, fixed rule","kernel average, oracle h","mixture start (HG), oracle h","mixture x ratio, oracle h","  same with labels, orc. h","squared, labels, orc. h"};
  const int M=7,Z=5;printf("%s (mass on grid %.6f), reps %d\n%-26s",name.c_str(),tot,reps,"n E H^2");
  vector<int>ns;for(int i=4;i<c;i++)ns.push_back(atoi(v[i]));vector<vector<string>>out(M+Z),dif(M+Z);V kb;
  for(int n:ns){vector<V>R(reps,V(M+Z*B));V Kc(reps);
    #pragma omp parallel for schedule(dynamic)
    for(int r=0;r<reps;r++){mt19937_64 G(seed*1000003+r*7919+n);uniform_real_distribution<double>U;V X(n);
      for(auto&x:X){double u=U(G);size_t k=0;while(k+1<D.size()&&u>D[k].w){u-=D[k].w;k++;}x=cdraw(D[k],G);}
      Fit bs,ft;double bic=1e300;int kb=1;for(int K=1;K<=max(5,K0);K++){Fit f=em(X,K,G);if(K==K0)ft=f;double b=-2*f.ll+(3*K-1)*log(n);if(b<bic){bic=b;bs=f;kb=K;}
        }
      Kc[r]=kb;V p=gmm(ft,g);V st=p;R[r][0]=hell(p,g);p=label(ft,X,g,0);R[r][1]=hell(p,g);p=label(ft,X,g,.6);R[r][2]=hell(p,g);p=scores(ft,X,g);R[r][3]=hell(p,g);
      {V p1,p2;started(ft,X,g,.3,p1,p2);for(size_t j=0;j<p1.size();j++)p1[j]=.25*st[j]+.75*p1[j];R[r][6]=hell(p1,g);}
      p=gmm(bs,g);R[r][4]=hell(p,g);p=label(bs,X,g,0);R[r][5]=hell(p,g);
      int Gn=g.x.size();V wi(n);for(int i=0;i<n;i++){double T=1e-300;for(int k=0;k<K0;k++)T+=ft.w[k]*nd(X[i],ft.m[k],ft.v[k]);wi[i]=1/T;}
      for(int b=0;b<B;b++){V a(Gn),q(Gn);double A=-.5/bw[b]/bw[b];for(int i=0;i<n;i++){double x0=X[i],w=wi[i];for(int j=0;j<Gn;j++){double d=g.x[j]-x0,e=exp(A*d*d);a[j]+=e;q[j]+=w*e;}}
        for(int j=0;j<Gn;j++)q[j]*=st[j];R[r][M+b]=hell(a,g);R[r][M+B+b]=hell(q,g);
        double H=bw[b]*bw[b];V u(Gn);for(int k=0;k<K0;k++)for(int j=0;j<Gn;j++)u[j]+=ft.w[k]*nd(g.x[j],ft.m[k],ft.v[k]+H);
        for(int j=0;j<Gn;j++)a[j]=a[j]<1e-290||u[j]<1e-290?0:a[j]*(st[j]/u[j]);R[r][M+2*B+b]=hell(a,g);
        V p1,p2;started(ft,X,g,H*1.6,p1,p2);R[r][M+3*B+b]=hell(p1,g);R[r][M+4*B+b]=hell(p2,g);}}
    auto stat=[&](int k){double m=0,s=0;for(auto&q:R)m+=q[k]/reps;for(auto&q:R)s+=(q[k]-m)*(q[k]-m);char t[64];snprintf(t,64,"%.3f(%.3f)",n*m,n*sqrt(s/reps/(reps-1)));return make_pair(m,string(t));};
    auto pd=[&](int k){double m=0,s=0;for(auto&q:R)m+=(q[k]-q[1])/reps;for(auto&q:R){double d=q[k]-q[1]-m;s+=d*d;}char t[64];snprintf(t,64,"%+.3f(%.3f)",n*m,n*sqrt(s/reps/(reps-1)));return string(t);};
    for(int k=0;k<M;k++){out[k].push_back(stat(k).second);dif[k].push_back(pd(k));}
    for(int z=0;z<Z;z++){int bi=0;auto best=stat(M+z*B);for(int b=1;b<B;b++){auto q=stat(M+z*B+b);if(q.first<best.first)best=q,bi=b;}out[M+z].push_back(best.second);char t[32];snprintf(t,32," h%.2f",z<3?bw[bi]:bw[bi]*sqrt(1.6));dif[M+z].push_back(pd(M+z*B+bi)+t);}
    double q=0;for(double k:Kc)q+=(k==K0);kb.push_back(q/reps);printf("%14d",n);}
  printf("\n");for(int k=0;k<M+Z;k++){printf("%-26s",nm[k]);for(auto&s:out[k])printf("%14s",s.c_str());printf("  | minus labels:");for(auto&s:dif[k])printf(" %s",s.c_str());printf("\n");}
  printf("%-26s","BIC picks true K");for(double k:kb)printf("%14.2f",k);printf("\n\n");}
