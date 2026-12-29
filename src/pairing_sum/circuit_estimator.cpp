// QM pairing estimator of physics/9712041 (Sec. 3, "QM"): p(x|X) ∝ |haf A(x)|^2, A(u)=exp(-u^2/2s), s=m v e^{it}, v = sample variance.
// haf A(x) = sum_i c_i A(x-X_i), c_i = haf(X without i). Compared with c_i = 1 (simple squared kernel).
// RULE fixed before running: pairing "wins" a law if mean(pairing - simple) < -3 s.e. with the same way of choosing settings
// (a) best fixed setting in hindsight for each, (b) settings chosen from the data by leave-two-out likelihood for each.
// Also: singles+pairs (parity repaired), and |permanent|^2 (all loops), hindsight only.
#include <bits/stdc++.h>
using namespace std; typedef complex<double> C; typedef vector<double> V; typedef vector<C> VC;
const int GX=181; const double LO=-9,DX=.1;
double gs(double x,double m,double v){return exp(-(x-m)*(x-m)/(2*v))/sqrt(2*M_PI*v);}
struct Law{const char*n;V w,m,v;}; 
Law LAWS[4]={{"gaussian",{1},{0},{1}},{"near: slight skew",{.8,.2},{-.2,.8},{.85,.85}},{"near: heavy tail",{.8,.2},{0,0},{.8,1.8}},{"far: two bumps",{.5,.5},{-1.5,1.5},{.36,.36}}};
double hell(V p,const V&f){double Z=0,h=0;for(double q:p)Z+=q;Z*=DX;for(int g=0;g<GX;g++)h+=sqrt(p[g]/Z*f[g]);return 1e3*(1-h*DX);}

// Finite-coupling circuit: angles theta=t exp(-u^2/2s). amp(x)=2^-n sum_eps prod(eps_i+del) e^{iE} i sin(sum_j theta_0j eps_j)/(1+|del|^2)^{n/2}. P(all read 1)=|amp|^2.
void amp(const V&X,double s,double t,C del,const V&q,V&P){int n=X.size(),G=q.size();vector<float> K(n*G),f(G),re(G,0),im(G,0);V T(n*n);for(int i=0;i<n;i++){for(int g=0;g<G;g++){double d=q[g]-X[i];K[i*G+g]=t*exp(-d*d/(2*s));}for(int j=0;j<n;j++){double d=X[i]-X[j];T[i*n+j]=i==j?0:t*exp(-d*d/(2*s));}}
 vector<int> e(n,1);for(int g=0;g<G;g++){f[g]=0;for(int i=0;i<n;i++)f[g]+=K[i*G+g];}double E=0;for(int i=0;i<n;i++)for(int j=0;j<i;j++)E+=T[i*n+j];
 for(unsigned m=0;;){C w=polar(1.,E);for(int i=0;i<n;i++)w*=C(e[i])+del;float a=w.real(),b=w.imag();for(int g=0;g<G;g++){float y=sinf(f[g]);re[g]+=a*y;im[g]+=b*y;}
  m++;if(m>>n)break;int k=__builtin_ctz(m);double h=0;for(int j=0;j<n;j++)h+=T[k*n+j]*e[j];E-=2*e[k]*h;e[k]=-e[k];float c=2*e[k];for(int g=0;g<G;g++)f[g]+=c*K[k*G+g];}
 double z=pow(4.*(1+norm(del)),-n);P.resize(G);for(int g=0;g<G;g++)P[g]=z*((double)re[g]*re[g]+(double)im[g]*im[g]);}
int main(int ac,char**av){int n=atoi(av[1]),R=atoi(av[2]),seed=atoi(av[3]),np=atoi(av[4]);V gr(GX);for(int g=0;g<GX;g++)gr[g]=LO+g*DX;
 if(n==0){printf("chance that every qubit reads 1, x drawn from the density (Gaussian data, width 1.12)\n   n   t=0.3      t=0.785    0.785+singles  photon bound 0.827^n\n");
  for(int n=3;n<=19;n+=2){double S[3]={0,0,0};int R=n>15?16:60;
   #pragma omp parallel for reduction(+:S[:3])
   for(int r=0;r<R;r++){mt19937_64 rg(r*77+n);normal_distribution<>z;V X(n);for(auto&x:X)x=z(rg);double mu=0,v=0;for(double x:X)mu+=x/n;for(double x:X)v+=(x-mu)*(x-mu)/n;V P;for(int k=0;k<3;k++){double t=k?M_PI/4:.3;amp(X,1.12*v,t,k==2?polar(sqrt(t),M_PI/4):C(0),gr,P);double a=0;for(int g=0;g<GX;g++)a+=P[g]*gs(gr[g],0,1)*DX;S[k]+=a/R;}}
   printf("  %2d   %.2e   %.2e   %.2e       %.2e\n",n,S[0],S[1],S[2],pow(3*sqrt(3)/2/M_PI,n));}return 0;}
 V ms;for(int i=0;i<8;i++)ms.push_back(.1*pow(30,i/7.));struct K{const char*n;double t;bool d;};K ks[]={{"circuit t=0.3, pairs",.3,0},{"circuit t=0.785, pairs",M_PI/4,0},{"circuit t=0.3, singles too",.3,1},{"circuit t=0.785, singles too",M_PI/4,1}};
 for(auto&L:LAWS){if(ac>5&&&L-LAWS!=atoi(av[5]))continue;V f(GX);for(int g=0;g<GX;g++)for(size_t k=0;k<L.w.size();k++)f[g]+=L.w[k]*gs(gr[g],L.m[k],L.v[k]);const int Q=11;vector<V>E(Q,V(R));
  #pragma omp parallel for schedule(dynamic)
  for(int rep=0;rep<R;rep++){mt19937_64 rg(seed*1000003ull+rep*7919ull);uniform_real_distribution<>u;normal_distribution<>z;V X(n);for(auto&x:X){double q=u(rg);size_t k=0;while(k+1<L.w.size()&&q>L.w[k]){q-=L.w[k];k++;}x=L.m[k]+sqrt(L.v[k])*z(rg);}
   double mu=0,v=0;for(double x:X)mu+=x/n;for(double x:X)v+=(x-mu)*(x-mu)/n;V p(GX);for(int g=0;g<GX;g++)p[g]=gs(gr[g],mu,v);E[0][rep]=hell(p,f);
   for(int k=-1;k<4;k++){vector<V> D(8);V sc(8,0);for(int a=0;a<8;a++){double s=ms[a]*v;auto den=[&](const V&Y,const V&q,V&P){if(k>=0){amp(Y,s,ks[k].t,ks[k].d?polar(sqrt(ks[k].t),M_PI/4):C(0),q,P);return;}P.assign(q.size(),0);for(size_t g=0;g<q.size();g++){double t=0;for(double y:Y)t+=exp(-(q[g]-y)*(q[g]-y)/(2*s));P[g]=t*t;}};
      den(X,gr,D[a]);double Z=0;for(double y:D[a])Z+=y*DX;for(double&y:D[a])y/=Z;int c=0;for(int o=1;o<n&&c<np;o++)for(int i=0;i<n&&c<np;i++,c++){int j=(i+o)%n;V Y;for(int l=0;l<n;l++)if(l!=i&&l!=j)Y.push_back(X[l]);V q=gr,P;q.push_back(X[i]);den(Y,q,P);double Z=0;for(int g=0;g<GX;g++)Z+=P[g]*DX;sc[a]+=log(max(P[GX],1e-300)/max(Z,1e-300));}sc[a]*=double(n)/c;}
     int b=max_element(sc.begin(),sc.end())-sc.begin();E[1+2*(k+1)][rep]=hell(D[b],f);V m(GX,0);for(int a=0;a<8;a++)for(int g=0;g<GX;g++)m[g]+=exp(sc[a]-sc[b])*D[a][g];E[2+2*(k+1)][rep]=hell(m,f);}}
  auto st=[&](const V&d){double a=0,b=0;for(double y:d)a+=y/R;for(double y:d)b+=(y-a)*(y-a);return make_pair(a,sqrt(b/(R-1.)/R));};
  printf("== %s n=%d R=%d: fitted Gaussian %.2f+-%.2f\n",L.n,n,R,st(E[0]).first,st(E[0]).second);for(int k=-1;k<4;k++){V a(R);for(int r=0;r<R;r++)a[r]=E[4+2*k][r]-E[2][r];printf("  %-29s one width %6.2f+-%.2f | averaged %6.2f+-%.2f | averaged minus simple averaged %+.2f+-%.2f\n",k<0?"simple squared":ks[k].n,st(E[3+2*k]).first,st(E[3+2*k]).second,st(E[4+2*k]).first,st(E[4+2*k]).second,st(a).first,st(a).second);}fflush(stdout);}
}