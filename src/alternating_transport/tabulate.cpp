// Exact classical table for the control that dephases the continuing column.
// Each conditional kernel is computed from coherent amplitudes, including phases.
#include "alternate.cpp"
template<class T> void tables(int m,int b,int g,double a,double u,double c,int md,int S,const int* X,int* O,uint64_t seed){
 const int d=m/b,D=1<<g;
 auto angle=[&](int k){return a*std::exp2(-u*(k/d));};
 Basis base(g);RNG rnd(seed);I order(m),in(m),out(m);
 for(int k=0;k<m;k++)order[k]=(k%d)*b+k/d;
 std::vector<Block> first(g+1);
 for(int w=0;w<=g;w++){first[w].words=base.words[w];first[w].init(g,a/2,0,base.ix);}
 struct Law{V cdf;const int* pairs;};
 I seen(8*b,-1),stage(m);std::vector<std::vector<Law>> kernels;
 std::vector<T> psi(D),tmp(base.sectors[g].pairs.size());
 for(int k=0;k<m-1;k++){
    int tag=8*(k/d)+4*(k==0)+2*(k==m-2)+((k+1)%d==0);
    if(seen[tag]<0){
       seen[tag]=kernels.size();kernels.emplace_back(D*D);
       Link<T> op(base,angle(k),angle(k+1),c*angle(k),md,k==m-2);
       for(int l=0;l<D;l++)for(int x=0;x<D;x++){
         int w=__builtin_popcount(l),q=w+__builtin_popcount(x);
         const auto& zone=base.sectors[q];auto& law=kernels.back()[l*D+x];
         auto& L=first[w];int ix=base.ix[l];
         for(int j=0;j<L.n;j++)psi[j]=(k==0?L.v[ix*L.n+j]:double(j==ix));
         op.transition(tmp.data(),x,w,zone,psi.data());
         double sum=0.;law.pairs=zone.pairs.data();law.cdf.resize(zone.pairs.size());
         for(int j=0;j<(int)law.cdf.size();j++)law.cdf[j]=(sum+=norm2(tmp[j]));
       }
    }
    stage[k]=seen[tag];
 }
 for(int i=0;i<S;i++){
    for(int k=0;k<m;k++){
       int word=0;
       for(int r=0;r<g;r++)word|=((X[i*g+r]>>order[k])&1)<<r;
       in[k]=word;
    }
    int l=in[0];
    for(int k=0;k<m-1;k++){
       const auto& law=kernels[stage[k]][l*D+in[k+1]];
       const auto& C=law.cdf;
       int j=std::upper_bound(C.begin(),C.end(),rnd()*C.back())-C.begin();
       int pair=law.pairs[std::min(j,int(C.size())-1)];
       out[k]=pair&(D-1);l=pair>>g;
    }
    out[m-1]=l;
    for(int r=0;r<g;r++){
       int v=0;for(int k=0;k<m;k++)v|=((out[k]>>r)&1)<<order[k];
       O[i*g+r]=v;
    }
 }
}
extern "C" void tab(int m,int b,int g,double a,double u,double c,int md,int S,const int* X,int* O,uint64_t seed){
 if(md==4)tables<double>(m,b,g,a,u,c,md,S,X,O,seed);
 else tables<C>(m,b,g,a,u,c,md,S,X,O,seed);
}
