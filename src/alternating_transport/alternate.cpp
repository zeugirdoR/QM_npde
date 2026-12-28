// Column sweep of the alternating two-dimensional circuit. Only one active column
// enters each new link. Charge sectors are exact, with no low-rank approximation.
#include "group.cpp"
#include <numeric>
struct Pair {int a,b;};
struct Rot {
 double c,s;
 Rot(double t=0):c(std::cos(t)),s(std::sin(t)){}
};
template<class T>void rotate(T* states,int size,int stride,const std::vector<Pair>& edges,Rot r,bool full){
 const double c=r.c,s=r.s;
 for(auto e:edges){
    T *x=states+stride*e.a,*y=states+stride*e.b;
    for(int i=0;i<stride;i++){
        auto a=x[i],b=y[i];
        if(full){auto delta=s*s*(b-a);x[i]=a+delta;y[i]=b-delta;}
        else{x[i]=c*a-s*b;y[i]=s*a+c*b;}
    }
 }
}
struct Edge{
  int left,right;
};
struct Sector{
 I pairs,index,start;
 std::vector<std::vector<Pair>> moves;
 void init(int g,int q){
    int D=1<<g;index.resize(D*D,-1);start.resize(D+1);moves.resize(3*g);
    for(int y=0;y<D;y++){
        start[y]=pairs.size();
        for(int z=0;z<D;z++)if(__builtin_popcount(y)+__builtin_popcount(z)==q){
            index[y+z*D]=pairs.size();pairs.push_back(y+z*D);
        }
    }
    start[D]=pairs.size();
    for(int i=0;i<3*g;i++){
        if(i==g-1||i==2*g-1)continue;
        int j=i>=2*g?i-2*g:i,k=i>=2*g?i-g:i+1;
        for(int l=0;l<(int)pairs.size();l++){
            int v=pairs[l];if(!((v>>j)&1)&&((v>>k)&1))moves[i].push_back({l,index[v^(1<<j)^(1<<k)]});
        }
    }
 }
};
struct Basis{
 int g,D;std::vector<I> words; I ix;std::vector<Sector> sectors;
 Basis(int G):g(G),D(1<<g),words(g+1),ix(D),sectors(2*g+1){
    for(int x=0;x<D;x++){auto& w=words[__builtin_popcount(x)];ix[x]=w.size();w.push_back(x);}
    for(int q=0;q<=2*g;q++)sectors[q].init(g,q);
 }
};
template<class T>struct Link{
 int g;const Basis& base;double a,a2,beta;int mode;
 std::vector<std::vector<T>> bank;
 std::vector<Block> orig;
 bool last,full,mid,cut;
 Link(const Basis& bs,double aa,double aNext,double b,int md,bool final):g(bs.g),base(bs),a(aa),a2(aNext),beta(b),mode(md),orig(g+1),last(final),full(md==3),mid(md==2||md==5),cut(md==4||md==6){
   for(int w=0;w<=g;w++){
     orig[w].words=base.words[w];orig[w].init(g,.5*a2,full?3:0,base.ix);
   }
   if(g<=4){
      bank.resize((g+1)*base.D);
      for(int l=0;l<=g;l++)for(int x=0;x<base.D;x++){
        const auto& zone=base.sectors[l+__builtin_popcount(x)];
        int n=base.words[l].size(),N=zone.pairs.size();auto& A=bank[l*base.D+x];
        A.assign(n*N,T(0.));prepare(A.data(),x,l,zone,n,nullptr);evolve(A.data(),zone,n);
      }
   }
 }
 void prepare(T* A,int x,int l,const Sector& zone,int stride,const T* psi){
    int w=__builtin_popcount(x);const auto& R=orig[w];auto& left=base.words[l];
    for(int j=0;j<R.n;j++){
       int y=R.words[j];double r=mid?double(y==x):R.v[base.ix[x]*R.n+j];
       if(!r)continue;
       for(int i=0;i<(int)left.size();i++){
           int z=left[i];T a0=(full||mode==7)?1.:ph<T>(z&y);
           int k=zone.index[z+(y<<g)]*stride;
           if(psi)A[k]=psi[i]*a0*r;else A[k+i]=a0*r;
       }
    }
 }
 void evolve(T* A,const Sector& zone,int stride){
    auto gate=[&](int i,Rot r){rotate(A,zone.pairs.size(),stride,zone.moves[i],r,full);};
    auto sweep=[&](int offset,double t){
        Rot r(t*.5);
        for(int i=0;i<g-1;i++)gate(i+offset,r);
        for(int i=g-2;i>=0;i--)gate(i+offset,r);
    };
    Rot r(beta);for(int i=0;i<g;i++)gate(i+2*g,r);
    sweep(0,-a);sweep(g,beta);
    if(last)sweep(g,-a2);
 }
 void transition(T* tmp,int x,int l,const Sector& zone,const T* psi){
    int N=zone.pairs.size(),n=base.words[l].size();
    if(g>4){
       std::fill_n(tmp,N,T(0.));prepare(tmp,x,l,zone,1,psi);evolve(tmp,zone,1);return;
    }
    auto& A=bank[l*base.D+x];
    for(int j=0;j<N;j++){
        auto h=&A[j*n];T v=0.;
        for(int k=0;k<n;k++)v+=h[k]*psi[k];
        tmp[j]=v;
    }
 }
};
template<class T>void plan(int m,int b,int g,double a,double u,double c,int mode,int S,const int* X,int* O,uint64_t seed,const int* F,double* mass){
  Basis B(g);int d=m/b;RNG rand(seed);std::vector<Link<T>> stages;
  bool full=mode==3,mid=(mode==2||mode==5),cut=(mode==4||mode==6);
  auto angle=[&](int k){return a*std::exp2(-u*(k/d));};
  I order(m),in(m),out(m),target(m);
  for(int k=0;k<m;k++)order[k]=(k%d)*b+k/d;
  std::vector<Block> first(g+1);
  for(int w=0;w<=g;w++){
     first[w].words=B.words[w];first[w].init(g,a/2,full?3:0,B.ix);
  }
  I stage(m);I seen(b*4,-1);
  stages.reserve(3*b);
  for(int k=0;k<m-1;k++){
      int tag=4*(k/d)+2*int(k==m-2)+int((k+1)%d==0);
      if(seen[tag]<0){
         seen[tag]=stages.size();
         stages.emplace_back(B,angle(k),angle(k+1),c*angle(k),mode,k==m-2);
      }
      stage[k]=seen[tag];
  }
  std::vector<T> psi(B.D),tmp(B.sectors[g].pairs.size());V prob(tmp.size());
  for(int s=0;s<S;s++){
     for(int k=0;k<m;k++){
        int x=0,y=0;
        for(int r=0;r<g;r++){
           x|=((X[s*g+r]>>order[k])&1)<<r;
           if(F)y|=((F[s*g+r]>>order[k])&1)<<r;
        }
        in[k]=x;target[k]=y;
     }
     int l=__builtin_popcount(in[0]);auto& L=first[l];int i0=B.ix[in[0]]*L.n;
     if(mid){
        std::fill_n(psi.data(),L.n,T(0.));psi[rand.cdf(&L.cdf[i0],L.n)]=1.;
     }else for(int i=0;i<L.n;i++)psi[i]=L.v[i0+i];
     double pr=1.;
     for(int k=0;k<m-1;k++){
         auto& link=stages[stage[k]];
         int x=in[k+1],h=__builtin_popcount(x);
         if(mid){auto& R=link.orig[h];x=R.words[rand.cdf(&R.cdf[B.ix[x]*R.n],R.n)];}
         const auto& zone=B.sectors[l+h];int N=zone.pairs.size();
         link.transition(tmp.data(),x,l,zone,psi.data());
         double norm=0.;
         for(int z=0;z<N;z++){
            double w=full?std::real(tmp[z]):norm2(tmp[z]);
            norm+=w;prob[z]=norm;
         }
         int idx=-1,j;
         if(F){
             j=target[k];
             if(link.last)idx=zone.index[j+(target[k+1]<<g)];
         }else{
             double a0=rand()*norm;
             idx=std::min(N-1,int(std::upper_bound(prob.data(),prob.data()+N,a0)-prob.data()));
             j=zone.pairs[idx]&(B.D-1);
         }
         int left=zone.start[j],right=zone.start[j+1];
         out[k]=j;
         if(link.last){
             if(F)pr*=idx<0?0.:(full?std::real(tmp[idx]):norm2(tmp[idx]));
             else out[k+1]=zone.pairs[idx]>>g;
             break;
         }
         l=l+h-__builtin_popcount(j);
         if(left==right){pr=0.;break;}
         if(cut&&!F){
             std::fill_n(psi.data(),right-left,T(0.));psi[idx-left]=1.;
         }else{
             double w=0.;for(int z=left;z<right;z++)w+=full?std::real(tmp[z]):norm2(tmp[z]);
             if(F)pr*=w;
             if(w<=0.){pr=0.;if(!F){O[0]=-1;return;}break;}
             double div=full?1./w:1./std::sqrt(w);
             for(int z=left;z<right;z++)psi[z-left]=tmp[z]*div;
         }
     }
     if(F)mass[s]=pr;
     else for(int r=0;r<g;r++){
        int z=0;for(int k=0;k<m;k++)z|=((out[k]>>r)&1)<<order[k];O[s*g+r]=z;
     }
  }
}
// Fully dephased circuit via independent stochastic exchanges, linear in circuit size.
void stochastic(int m,int b,int g,double a,double u,double c,int S,const int* X,int* O,uint64_t seed){
 const int d=m/b;RNG rng(seed);I order(m);V orig(m),hor(m),mix(m);
 auto sq=[](double t){auto s=std::sin(t);return s*s;};
 for(int k=0;k<m;k++){
     order[k]=(k%d)*b+k/d;double t=a*std::exp2(-u*(k/d));
     orig[k]=sq(t/2);hor[k]=sq(c*t);mix[k]=sq(c*t/2);
 }
 for(int z=0;z<S;z++){
    auto p=O+z*g;std::copy_n(X+z*g,g,p);
    auto sweep=[&](int k,double t){
       for(int i=0;i<2*g-2;i++){
          int j=std::min(i,2*g-3-i);
          int h=(p[j]^p[j+1])&(1<<order[k]);
          if(h&&rng()<t){p[j]^=h;p[j+1]^=h;}
       }
    };
    for(int k=0;k<m;k++)sweep(k,orig[k]);
    for(int k=0;k<m-1;k++){
       for(int j=0;j<g;j++)if((((p[j]>>order[k])^(p[j]>>order[k+1]))&1)&&rng()<hor[k])p[j]^=(1<<order[k])|(1<<order[k+1]);
       sweep(k+1,mix[k]);
    }
    for(int k=0;k<m;k++)sweep(k,orig[k]);
 }
}
extern "C" void alt(int m,int b,int g,double a,double u,double c,int mode,int S,const int* X,int* O,uint64_t seed,const int* F,double* mass){
 if(mode==3&&!F){stochastic(m,b,g,a,u,c,S,X,O,seed);return;}
 if(mode==1||mode==5||mode==6)plan<C>(m,b,g,a,u,c,mode,S,X,O,seed,F,mass);
 else plan<double>(m,b,g,a,u,c,mode,S,X,O,seed,F,mass);
}
