// One pass over ordinary addressed observations. No wavefunction or joint grid.
#include <cstdint>
#include <algorithm>
extern "C" void learn(int mode, int n, int bits, int C, const int64_t* a,
                      const int64_t* y, double* p, int64_t* visits) {
    const int B=1<<bits, T=B-1;
    std::fill(p,p+C*T,mode ? .5 : 0.);
    std::fill(visits,visits+C*T,0);
    for(int i=0;i<n;++i) {
        const int base=a[i]*T; int prefix=0;
        for(int j=0;j<bits;++j) {
            const int bit=(y[i]>>(bits-1-j))&1, node=base+prefix;
            const int64_t t=++visits[node];
            if(mode) p[node]+=(bit-p[node])/(t+double(B>>(j+1)));
            else p[node]+=bit;
            prefix=prefix*2+1+bit;
        }
    }
    if(!mode) for(int c=0;c<C;++c) for(int j=0;j<bits;++j) {
        const int w=B>>(j+1);
        for(int k=(1<<j)-1;k<(2<<j)-1;++k) {
            const int r=c*T+k;
            p[r]=(p[r]+.5*w)/(visits[r]+double(w));
        }
    }
}
