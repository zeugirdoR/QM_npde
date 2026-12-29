// QM pairing estimator of physics/9712041 (Sec. 3, "QM"): p(x|X) ∝ |haf A(x)|^2, A(u)=exp(-u^2/2s), s=m v e^{it}, v = sample variance.
// haf A(x) = sum_i c_i A(x-X_i), c_i = haf(X without i). Compared with c_i = 1 (simple squared kernel).
// RULE fixed before running: pairing "wins" a law if mean(pairing - simple) < -3 s.e. with the same way of choosing settings
// (a) best fixed setting in hindsight for each, (b) settings chosen from the data by leave-two-out likelihood for each.
// Also: singles+pairs (parity repaired), and |permanent|^2 (all loops), hindsight only.
#include <bits/stdc++.h>
using namespace std; typedef complex<double> C; typedef vector<double> V; typedef vector<C> VC;
const int GX=361; const double LO=-9,DX=.05;
double gs(double x,double m,double v){return exp(-(x-m)*(x-m)/(2*v))/sqrt(2*M_PI*v);}
struct Law{const char*n;V w,m,v;}; 
Law LAWS[4]={{"gaussian",{1},{0},{1}},{"near: slight skew",{.8,.2},{-.2,.8},{.85,.85}},{"near: heavy tail",{.8,.2},{0,0},{.8,1.8}},{"far: two bumps",{.5,.5},{-1.5,1.5},{.36,.36}}};
void hafs(const VC&A,int n,VC&H,double single){ // H[mask]: sum over matchings of mask; single=0 perfect, 1 allows singles
  H.assign(1u<<n,0);H[0]=1; for(unsigned S=1;S<(1u<<n);S++){ if(single==0&&(__builtin_popcount(S)&1))continue; int a=31-__builtin_clz(S);unsigned R=S^(1u<<a);
    double re=single*H[R].real(),im=single*H[R].imag(); for(unsigned q=R;q;q&=q-1){int b=__builtin_ctz(q);const C&x=A[a*n+b],&y=H[R^(1u<<b)];re+=x.real()*y.real()-x.imag()*y.imag();im+=x.real()*y.imag()+x.imag()*y.real();} H[S]=C(re,im);} }
void minors(const VC&A,int n,VC&M){ // M[r*n+c]: permanent of zero-diagonal A without row r, column c
  VC F(1u<<n,0),B(1u<<n,0);F[0]=B[0]=1; for(unsigned S=1;S<(1u<<n);S++){int k=__builtin_popcount(S);C f=0,b=0;for(unsigned q=S;q;q&=q-1){int c=__builtin_ctz(q);if(c!=k-1)f+=A[(k-1)*n+c]*F[S^(1u<<c)];if(c!=n-k)b+=A[(n-k)*n+c]*B[S^(1u<<c)];}F[S]=f;B[S]=b;}
  M.assign(n*n,0);unsigned U=(1u<<n)-1; for(unsigned S=0;S<U;S++){int r=__builtin_popcount(S);for(unsigned q=U^S;q;q&=q-1){int c=__builtin_ctz(q);M[r*n+c]+=F[S]*B[(U^S)^(1u<<c)];}} }
double hell(V p,const V&f){double Z=0,h=0;for(double q:p)Z+=q;Z*=DX;for(int g=0;g<GX;g++)h+=sqrt(p[g]/Z*f[g]);return 1e3*(1-h*DX);}

// Width averaging. Real kernels A_s(u)=exp(-u^2/2s); 1997 two-loops have s=h^2/2. Prior dh/h = uniform on the geometric grid.
// RULE (fixed before running): a pairing version wins a law if its error is below BOTH 'simple squared, averaged' and '1997 classical, averaged' by > 3 s.e.
int main(int ac,char**av){int n=atoi(av[1]),R=atoi(av[2]),seed=atoi(av[3]);const int W=16;V ms;for(int i=0;i<W;i++)ms.push_back(.03*pow(4/.03,i/(W-1.)));
 const char*NM[]={"fitted Gaussian","ordinary kernel, one width","1997 classical paths, averaged","simple squared, one width","simple squared, averaged","pairs, one width","pairs, averaged, 1997 weights","pairs, averaged, normalized weights","pairs, averaged, predictive weights","pairs, widths interfere (shared)","pairs, widths interfere (per pair)","pairs, per pair, spread 4x, tuned","singles+pairs, one width","singles+pairs, averaged"};const int Q=14;
 for(auto&L:LAWS){V f(GX);for(int g=0;g<GX;g++)for(size_t k=0;k<L.w.size();k++)f[g]+=L.w[k]*gs(LO+g*DX,L.m[k],L.v[k]);vector<V> E(Q,V(R));V mw(R),mw2(R);
  #pragma omp parallel for schedule(dynamic)
  for(int rep=0;rep<R;rep++){mt19937_64 rg(seed*1000003ull+rep*7919ull);uniform_real_distribution<>u;normal_distribution<>z;V X(n);
   for(auto&x:X){double q=u(rg);size_t k=0;while(k+1<L.w.size()&&q>L.w[k]){q-=L.w[k];k++;}x=L.m[k]+sqrt(L.v[k])*z(rg);}
   double mu=0,v=0;for(double x:X)mu+=x/n;for(double x:X)v+=(x-mu)*(x-mu)/n;V p(GX);for(int g=0;g<GX;g++)p[g]=gs(LO+g*DX,mu,v);E[0][rep]=hell(p,f);
   // ordinary kernel, one width (leave-one-out), and 1997 classical path sum averaged over h
   {double bl=-1e300;V pa(GX,0);vector<V> lp(W,V(GX));double mx=-1e300;for(int a=0;a<W;a++){double h2=2*ms[a]*v;V S(n);for(int g=0;g<GX;g++){p[g]=0;for(double x:X)p[g]+=gs(LO+g*DX,x,h2);}double l=0;for(int i=0;i<n;i++){for(int j=0;j<n;j++)if(j!=i)S[i]+=gs(X[i],X[j],h2);l+=log(S[i]+1e-300);}if(l>bl){bl=l;E[1][rep]=hell(p,f);}
     for(int g=0;g<GX;g++){double t=log(p[g]+1e-300);for(int i=0;i<n;i++)t+=log(S[i]+gs(LO+g*DX,X[i],h2)+1e-300);lp[a][g]=t;mx=max(mx,t);}}for(int a=0;a<W;a++)for(int g=0;g<GX;g++)pa[g]+=exp(lp[a][g]-mx);E[2][rep]=hell(pa,f);}
   unsigned U=(1u<<n)-1;auto ker=[&](int a,double d){return exp(-d*d/(2*ms[a]*v));};
   // generic: coefficient vector from kernel mix (weights b over widths), returns amplitude on grid, leave-two-out score
   auto run=[&](const V&b,int e,V&amp,double&score){VC A(n*n);V G(n*n,0);for(int i=0;i<n;i++)for(int j=0;j<n;j++){double d=X[i]-X[j],t=0;for(int a=0;a<W;a++)if(b[a]){t+=b[a]*ker(a,d);for(int c=0;c<W;c++)if(b[c]){double s1=ms[a]*v,s2=ms[c]*v;G[i*n+j]+=b[a]*b[c]*sqrt(2*M_PI*s1*s2/(s1+s2))*exp(-d*d/(2*(s1+s2)));}}A[i*n+j]=t;}
     VC H;if(e)hafs(A,n,H,e==2);V c(n);for(int i=0;i<n;i++)c[i]=e?H[U^(1u<<i)].real():1;for(int g=0;g<GX;g++){double t=0;for(int i=0;i<n;i++){double q=0;for(int a=0;a<W;a++)if(b[a])q+=b[a]*ker(a,LO+g*DX-X[i]);t+=c[i]*q;}amp[g]=t;}
     score=0;for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(i!=j){unsigned T=U^(1u<<i)^(1u<<j);double t=0,N=0;V d(n,0);for(int k=0;k<n;k++)if(T>>k&1)d[k]=e?H[T^(1u<<k)].real():1;for(int k=0;k<n;k++){t+=d[k]*A[k*n+i].real();for(int r=0;r<n;r++)N+=d[k]*d[r]*G[k*n+r];}score+=log(max(t*t,1e-300)/max(N,1e-300));}score/=n-1;};
   auto one=[&](const vector<V>&am,const V&sc){int k=max_element(sc.begin(),sc.end())-sc.begin();V q(GX);for(int g=0;g<GX;g++)q[g]=am[k][g]*am[k][g];return hell(q,f);};
   auto mixp=[&](const vector<V>&am,V lw,bool pred){V q(GX,0);double mx=-1e300;V Nn(am.size(),0);for(size_t a=0;a<am.size();a++){if(pred)for(int g=0;g<GX;g++)Nn[a]+=am[a][g]*am[a][g];lw[a]-=pred?log(max(Nn[a],1e-300)):0;}for(size_t a=0;a<am.size();a++)for(int g=0;g<GX;g++)mx=max(mx,lw[a]+2*log(fabs(am[a][g])+1e-150));for(size_t a=0;a<am.size();a++)for(int g=0;g<GX;g++)q[g]+=exp(lw[a]+2*log(fabs(am[a][g])+1e-150)-mx);return hell(q,f);};
   for(int e=0;e<3;e++){vector<V> am(W,V(GX));V sc(W);for(int a=0;a<W;a++){V b(W,0);b[a]=1;run(b,e,am[a],sc[a]);}
     if(e==0){E[3][rep]=one(am,sc);E[4][rep]=mixp(am,sc,1);}
     if(e==1){E[5][rep]=one(am,sc);V w1(W),w2(W);for(int a=0;a<W;a++){w1[a]=-(n+1)*log(ms[a]);w2[a]=-(n+1)/4.*log(ms[a]);}E[6][rep]=mixp(am,w1,0);E[7][rep]=mixp(am,w2,0);E[8][rep]=mixp(am,sc,1);
       V t(GX,0);for(int g=0;g<GX;g++){for(int a=0;a<W;a++)t[g]+=exp(w2[a]/2)*am[a][g];t[g]*=t[g];}E[9][rep]=hell(t,f);
       double num=0,den=0,nu2=0,de2=0;for(int a=0;a<W;a++){double q1=0,m1=0;for(int g=0;g<GX;g++)m1+=am[a][g]*am[a][g];q1=m1*exp(w1[a]);num+=q1*log(ms[a]);den+=q1;q1=m1*exp(w2[a]);nu2+=q1*log(ms[a]);de2+=q1;}mw[rep]=num/den;mw2[rep]=nu2/de2;}
     if(e==2){E[12][rep]=one(am,sc);E[13][rep]=mixp(am,sc,1);}}
   {V b(W),t(GX);double s;for(int a=0;a<W;a++)b[a]=pow(ms[a],-.25);run(b,1,t,s);for(double&y:t)y*=y;E[10][rep]=hell(t,f);vector<V> am;V sc;for(int a=2;a<W-2;a++){V b(W,0);for(int k=-2;k<=2;k+=2)b[a+k]=pow(ms[a+k],-.25);V q(GX);run(b,1,q,s);am.push_back(q);sc.push_back(s);}E[11][rep]=one(am,sc);}
  }
  auto st=[&](const V&d){double a=0,b=0;for(double y:d)a+=y/R;for(double y:d)b+=(y-a)*(y-a);return make_pair(a,sqrt(b/(R-1.)/R));};
  printf("== %s n=%d R=%d  (error x1000; differences: vs simple squared averaged, vs 1997 classical averaged) typical width: 1997 weights %.3f, normalized %.3f\n",L.n,n,R,exp(st(mw).first),exp(st(mw2).first));
  for(int q=0;q<Q;q++){V a(R),b(R);for(int r=0;r<R;r++)a[r]=E[q][r]-E[4][r],b[r]=E[q][r]-E[2][r];printf("  %-37s %7.2f+-%.2f  %+7.2f+-%.2f  %+7.2f+-%.2f\n",NM[q],st(E[q]).first,st(E[q]).second,st(a).first,st(a).second,st(b).first,st(b).second);}fflush(stdout);}
}