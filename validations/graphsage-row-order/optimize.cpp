// Offline, deterministic placement search. Input from plan.py, no device or SDK.
// c++ -std=c++17 -O3 optimize.cpp -o /tmp/rowopt
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>
using namespace std;
constexpr int C=16,R=32,P=C*R;
struct Demand {int u,v;};
using Row=array<int,C>;
array<Row,P> feature;
array<Row,R> countX;
using Hops=array<int,2*C>;
array<Hops,P> crossX;
array<Hops,R> rowLoad;
int columnLoad[C][2*R]{};
vector<Demand> demands;
vector<int> incident[P];
int rowOf[P], who[P];
int total;
void route(int k,int add){
    auto [u,v]=demands[k];
    int s=rowOf[u],d=rowOf[v];
    for(int y=min(s,d);y<max(s,d);y++) columnLoad[v%C][2*y+(s>d)]+=add;
    total+=add*abs(s-d);
}
void exchange(int p,int q){
    int a=who[p],b=who[q],i=p/C,j=q/C;
    for(int k:incident[a]) route(k,-1);
    for(int k:incident[b]) if(demands[k].u!=a && demands[k].v!=a) route(k,-1);
    swap(rowOf[a],rowOf[b]);
    swap(who[p],who[q]);
    for(int k:incident[a]) route(k,1);
    for(int k:incident[b]) if(demands[k].u!=a && demands[k].v!=a) route(k,1);
    for(int l=0;l<C;l++){
        int d=feature[b][l]-feature[a][l];
        countX[i][l]+=d;
        countX[j][l]-=d;
    }
    for(int l=0;l<2*C;l++){
        int d=crossX[b][l]-crossX[a][l];
        rowLoad[i][l]+=d;
        rowLoad[j][l]-=d;
    }
}
double penalty[5233];
double cost(){
    double v=0;
    int a=0,b=0,f=0;
    for(auto &col:columnLoad) for(int n:col){v+=penalty[n];b=max(b,n);}
    for(auto &row:rowLoad) for(int n:row){v+=penalty[n];a=max(a,n);}
    for(auto &row:countX) for(int n:row){if(n>215) return 1.e12; f=max(f,n);v+=penalty[max(n-55,0)];}
    return a+1.5*b+0.6*f+0.001*total+0.05*v;
}
int main(int argc,char**argv){
    if(argc!=3) return 2;
    for(int i=0;i<5233;i++) penalty[i]=pow(i/100.,8.);
    for(int p=0;p<P;p++){
        who[p]=p;rowOf[p]=p/C;
        for(int i=0;i<C;i++){
            int f;
            if(!(cin>>f) || f<0 || f>215) return 2;
            feature[p][i]=f;
            countX[p/C][i]+=f;
        }
    }
    int u,v;
    while(cin>>u>>v){
        if(u<0||u>=P||v<0||v>=P||u==v) return 2;
        int k=demands.size();
        demands.push_back({u,v});
        incident[u].push_back(k);incident[v].push_back(k);
        for(int x=min(u%C,v%C);x<max(u%C,v%C);x++) {
            int i=2*x+(u%C>v%C);
            rowLoad[u/C][i]++; crossX[u][i]++;
        }
        route(k,1);
    }
    if(demands.size()!=5232) return 2;
    mt19937 gen(stoi(argv[1]));
    int steps=stoi(argv[2]);
    double score=cost(),best=score;
    array<int,P> found;
    copy(who,who+P,found.begin());
    for(int it=0;it<steps;it++){
        int p=gen()%P,q=gen()%R*C+p%C;
        if(p==q || (p%C==0 && min(p,q)<=32)) continue;
        exchange(p,q);
        double n=cost(),t=1.8*exp(-5.*it/steps);
        if(n<=score || exp((score-n)/t)>double(gen())/4294967296.){
            score=n;
            if(n<best){best=n;copy(who,who+P,found.begin());}
        }else exchange(p,q);
    }
    for(auto i:found) cout<<i<<" ";
    cout<<"\n";
}
