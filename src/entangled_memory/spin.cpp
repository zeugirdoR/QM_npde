// Exact arithmetic model in the permutation-symmetric subspace. No joint density grid.
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
using i64=std::int64_t;
template<int K> void roll(const std::vector<unsigned char>& stream,int w,double a,double twist,double* out) {
    constexpr int D=K+1;
    using Ket=std::array<double,D>;
    using Mat=std::array<Ket,D>;
    Mat R{},T{};R[0][0]=1.;
    double L=double(stream.size()+w), c=std::cos(.5*a/L), s=std::sin(.5*a/L);
    // Attach one spin at a time. Tensor product Ry(-a/L) in the Dicke basis.
    for (int k=1;k<=K;++k) {
        for(int i=0;i<=k;++i) for(int j=0;j<=k;++j) {
            double r=0;
            if(i<k && j<k)r+=std::sqrt(double((k-i)*(k-j)))*c*R[i][j];
            if(i<k && j>0)r+=std::sqrt(double((k-i)*j))*s*R[i][j-1];
            if(i>0 && j<k)r-=std::sqrt(double(i*(k-j)))*s*R[i-1][j];
            if(i>0 && j>0)r+=std::sqrt(double(i*j))*c*R[i-1][j-1];
            T[i][j]=r/k;
        }
        R=T;
    }
    for(int i=0;i<D;i++)for(int j=0;j<D;j++)T[i][j]=R[j][i];
    Ket real{},imag{},cs{},sn{};
    real[0]=std::exp2(-.5*K);
    for(int i=0;i<D;++i){
        if(i)real[i]=real[i-1]*std::sqrt(double(D-i)/i);
        double z=K-2*i;
        double phase=-twist*(z*z-K)/(2.*(K-1)*L);
        cs[i]=std::cos(phase);sn[i]=std::sin(phase);
    }
    for(unsigned char bit:stream){
        const Mat& U=bit?R:T;
        Ket u{},v{};
        for(int i=0;i<D;++i) {
            double x=0,y=0;
            for(int j=0;j<D;++j){x+=U[i][j]*real[j];y+=U[i][j]*imag[j];}
            u[i]=cs[i]*x-sn[i]*y;v[i]=sn[i]*x+cs[i]*y;
        }
        real=u;imag=v;
    }
    for(int i=0;i<D;++i)out[i]=real[i]*real[i]+imag[i]*imag[i];
}
extern "C" int run_bank(int K,int n,int bits,int C,const i64* addr,const i64* val,
                         double a,double twist,double* pmf,i64* visits) {
    if(n<0 || bits<1 || bits>10 || C<1 || C>(1<<bits))return 1;
    int B=1<<bits;
    std::vector<std::vector<unsigned char>> buffers(C*(B-1));
    for(int i=0;i<n;++i) {
        if(addr[i]<0 || addr[i]>=C || val[i]<0 || val[i]>=B)return 2;
        int off=addr[i]*(B-1),r=0;
        for(int j=bits-1;j>=0;--j) {
            const int bit=(val[i]>>j)&1;
            buffers[off+r].push_back(bit);
            r=r*2+1+bit;
        }
    }
    for(int j=0;j<C*(B-1);++j) {
        const auto& stream=buffers[j];
        visits[j]=stream.size();
        if(!visits[j])continue;
        int w=B,idx=j%(B-1)+1;
        while(idx){idx>>=1;w>>=1;}
        double* row=pmf+j*(K+1);
        switch(K){
#define SPIN(k) case k:roll<k>(stream,w,a,twist,row);break
            SPIN(2);SPIN(3);SPIN(4);SPIN(5);SPIN(6);SPIN(7);SPIN(8);SPIN(10);SPIN(12);SPIN(16);SPIN(24);SPIN(32);SPIN(34);
            default:return 3;
#undef SPIN
        }
    }
    return 0;
}
