// Label-preserving cyclic exchange. The quantum state need only hold non-tied switches.
#include <algorithm>
#include <complex>
#include <cmath>
#include <random>
#include <vector>
#include <cstdint>
#include <numeric>
using namespace std;
using C=complex<double>;
struct Random {
    mt19937_64 g;
    Random(uint64_t s):g(s){}
    double operator()(){return (g()>>11)*0x1.0p-53;}
};
struct Rot{
    double c,s;
    Rot(double a=0.):c(cos(a)),s(sin(a)){}
};
struct Site{int k,x,y,delta,gt;};
struct Link{int a,b,sa,sb;};
struct Group{
    int h,d,b,B,N,n;
    vector<int> id;vector<Site> site;vector<Link> edges;
    vector<int> linear;vector<unsigned int> nb;
    Group(int g,int dim,int bits):h(g/2),d(dim),b(bits),B(1<<bits),N(h*d),id(N),linear(N),nb(N){}
    void init(const int*x){
        site.clear();edges.clear();fill(id.begin(),id.end(),-1);
        for(int k=0;k<d;k++)for(int i=0;i<h;i++){
            int j=h+(i+k)%h;
            int lo=(x[i]>>(b*k))&(B-1),hi=(x[j]>>(b*k))&(B-1);
            if(lo==hi)continue;
            id[k*h+i]=(int)site.size();site.push_back({k,i,j,abs(lo-hi),int(lo>hi)});
        }n=site.size();
    }
    // Energy sum of z_rk z_rk' equals an integer quadratic on the switch bits.
    int quadratic(bool cycle){
        fill(linear.begin(),linear.end(),0);fill(nb.begin(),nb.end(),0);int base=0;
        for(int k=0;k<d-1+int(cycle&&d>2);k++){
            int l=(k+1)%d;
            for(int i=0;i<h;i++)for(int bot=0;bot<=1;bot++){
                int j=bot?(i+k-l+d*h)%h:i;
                int x=id[k*h+i],y=id[l*h+j];if(x<0||y<0)continue;
                if(x>y)swap(x,y);
                int a=site[x].gt^bot,c=site[y].gt^bot;
                edges.push_back({x,y,a,c});
                base+=a*c;linear[x]+=(1-2*a)*c;linear[y]+=(1-2*c)*a;
                nb[x]|=1u<<y;
            }
        }
        return base;
    }
    unsigned expand(unsigned z)const{
        unsigned out=0;for(int j=0;j<N;j++)if(id[j]>=0)out|=((z>>id[j])&1u)<<j;
        return out;
    }
    void emit(unsigned z,int* y)const{
        while(z){
            int i=__builtin_ctz(z);z&=z-1;auto& e=site[i];
            int v=(y[e.x]^y[e.y])&((B-1)<<(b*e.k));
            y[e.x]^=v;y[e.y]^=v;
        }
    }
};
template<class T> void layer(vector<T>&p,int n,const Rot* t,int dir){
    for(int i=0;i<n;i++){
        const int stride=1<<i;double c=t[i].c,s=t[i].s*dir;
        for(int j=0;j<(1<<n);j+=stride*2){
            T *a=p.data()+j,*b=a+stride;
            for(int k=0;k<stride;k++){
                T x=a[k],y=b[k];a[k]=x*c-y*s;b[k]=x*s+y*c;
            }
        }
    }
}
inline double wt(double v){return v*v;}
inline double wt(C v){return norm(v);}
template<class T>struct Program{
    vector<T> v,roots;vector<int8_t> energy;
    vector<Rot> angles,twice;
    vector<double> cdf;
    Program(double phi):roots(256),angles(30),twice(30){
        for(int j=-128;j<128;j++){
            if constexpr(is_same_v<T,double>)roots[128+j]=(j%2==0?1.:-1.);
            else roots[128+j]=polar(1.,phi*j);
        }
    }
    int draw(Random& r){
        double t=r();double sum=0.;
        for(int i=0;i<(int)v.size();i++){sum+=wt(v[i]);if(sum>t)return i;}
        return max_element(v.begin(),v.end(),[](T a,T b){return wt(a)<wt(b);})-v.begin();
    }
    int execute(Group& gr,const vector<Rot>& r,const vector<Rot>& w,int L,bool cut,bool closed,Random& rand,bool probabilities){
        int n=gr.n;const int M=1<<n;
        // All row comparisons are fixed before the circuit. Repeated edges are retained.
        int base=gr.quadratic(closed);
        for(int j=0;j<n;j++){angles[j]=r[gr.site[j].delta];twice[j]=w[gr.site[j].delta];}
        v.resize(M);energy.resize(M);
        energy[0]=base;
        for(int j=0;j<n;j++){
            int offset=1<<j;
            for(int z=0;z<offset;z++){
                int value=energy[z]+gr.linear[j];
                // Incidence from lower-numbered sites added below in ascending bit order.
                energy[z+offset]=value;
            }
        }
        for(auto e:gr.edges){
            int stride=1<<e.a,block=1<<e.b;
            int sign=(1-2*e.sa)*(1-2*e.sb);
            for(int k=block;k<M;k+=2*block)for(int j=k+stride;j<k+block;j+=stride*2)
                for(int i=j;i<j+stride;i++)energy[i]+=sign;
        }
        // Initialize the product of the first rotations without visiting zero amplitudes.
        v[0]=1.;
        for(int j=0;j<n;j++)for(int k=0;k<(1<<j);k++){
            v[k+(1<<j)]=v[k]*angles[j].s;v[k]*=angles[j].c;
        }
        for(int l=0;l<L;l++){
            int dir=(l%2?1:-1);
            for(int i=0;i<M;i++)v[i]*=roots[128+energy[i]];
            if(l==L-1||cut)layer(v,n,angles.data(),dir);
            else layer(v,n,twice.data(),dir);
            if(l<L-1&&cut){
                int z=draw(rand);fill(v.begin(),v.end(),T(0.));v[z]=1.;
                layer(v,n,angles.data(),dir);
            }
        }
        return probabilities?0:draw(rand);
    }
};
template<class T>int process(int g,int d,int b,double a,double u,double phi,int L,int mode,int S,const int* X,int* O,uint64_t seed,double* out){
    Group group(g,d,b);int B=group.B;Random rng(seed);Program<T> program(phi);
    vector<Rot> r(B),twice(B);vector<double> p(B);
    for(int z=1;z<B;z++){
        double x=double(z)/(B-1),dist=exp(-u*x*x),t=a*dist;r[z]=Rot(t);twice[z]=Rot(2*t);
        double c=cos(2*t);
        if(mode==2)p[z]=.5*(1.-pow(c,2*L));
        if(mode==3)p[z]=.5*(1.-c*c*pow(cos(4*t),L-1));
        if(mode==4)p[z]=a*dist;
    }
    for(int row=0;row<S;row++){
        const int* src=X+row*g;int* y=O+row*g;
        copy_n(src,g,y);group.init(src);
        int n=group.n;
        unsigned z=0;
        if(mode>=2&&mode<=4){
            for(int j=0;j<n;j++)if(rng()<p[group.site[j].delta])z|=1u<<j;
        }else if(mode==5){
            for(int k=0;k<d;k++)if(rng()<a)for(int i=g-1;i>0;i--){
                int j=int((i+1)*rng());int diff=(y[i]^y[j])&((B-1)<<(k*b));
                y[i]^=diff;y[j]^=diff;
            }
            continue;
        }else{
            if(n>23)return -1;
            z=program.execute(group,r,twice,L,mode==1,mode!=6,rng,out!=nullptr);
            if(out)for(int j=0;j<(1<<n);j++)out[group.expand(j)]=wt(program.v[j]);
        }
        group.emit(z,y);
    }
    return 0;
}
extern "C" int cycle(int g,int d,int b,double a,double u,double phi,int L,int mode,int S,const int* X,int* O,uint64_t seed,double* out){
    if(phi==acos(-1.))return process<double>(g,d,b,a,u,phi,L,mode,S,X,O,seed,out);
    return process<C>(g,d,b,a,u,phi,L,mode,S,X,O,seed,out);
}
