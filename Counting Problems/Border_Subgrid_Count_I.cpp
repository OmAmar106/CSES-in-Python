// Choose cpp when the time
// limit will for sure give tle in pypy
#include <bits/stdc++.h>
// #include <ext/pb_ds/assoc_container.hpp>
// #include <ext/pb_ds/tree_policy.hpp>
// using namespace __gnu_pbds;
using namespace std;
 
// #define INF LLONG_MAX
#define fastio ios::sync_with_stdio(false); cin.tie(nullptr); cout.tie(nullptr);
// #define len(arr) arr.size()
// #define f first
// #define s second
#define pb push_back
// #define all(x) x.begin(), x.end()
// #define range(i, n) for (int i = 0; i < (n); ++i)
// #define rangea(i, a, b) for (int i = (a); i < (b); ++i)
// #define int long long
// #define MOD1 998244353
// #define MOD 1000000007
// using vi = vector<int>;
// using vii = vector<vi>;
// using viii = vector<vii>;
// using ll = long long;
using pi = pair<int,int>;
#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
// mt19937 rng(chrono::steady_clock::now().time_since_epoch().count());
 
// #ifdef LOCAL
// #define dbg(x...) cout<<"["<<#x<<"] = "; print(x);
// #else
// #define dbg(x...)
// #endif
 
// template <typename T>
// using ordered_multiset = tree<
//     std::pair<T, int>,
//     null_type,
//     std::less<std::pair<T, int>>,
//     rb_tree_tag,
//     tree_order_statistics_node_update
// >;
// template<class T> bool chmin(T& a,const T& b){ if(b<a){ a=b; return 1;} return 0; }
// template<class T> bool chmax(T& a,const T& b){ if(a<b){ a=b; return 1;} return 0;}
// template<class T> using minpq = priority_queue<T,vector<T>,greater<T>>;
// template<class T> using maxpq = priority_queue<T>;
// template<typename T> istream& operator>>(istream& in, vector<T>& v) {for (auto& x : v) in >> x;return in;}
// template<typename T1, typename T2> istream& operator>>(istream& in, pair<T1, T2>& p) {in >> p.first >> p.second;return in;}
// template<class T> void _print(const T &x){ cout << x; }
// template<class T,class U> void _print(const pair<T,U> &p){cout<<"(";_print(p.first);cout<<",";_print(p.second);cout<<")";}
// template<class T>
// void _print(const vector<T> &v){
//     cout<<"[";bool f=0;
//     for(const auto &x: v){
//         if(f) cout<<", ";
//         _print(x);
//         f=1;
//     }
//     cout<<"]";
// }
// template<class T>
// void _print(const set<T> &v){
//     cout<<"{";
//     bool f=0;
//     for(const auto &x: v){
//         if(f) cout<<", ";
//         _print(x);
//         f=1;
//     }
//     cout<<"}";
// }
// template<class T>
// void _print(const unordered_set<T> &v){
//     cout<<"{";
//     bool f=0;
//     for(const auto &x: v){
//         if(f) cout<<", ";
//         _print(x);
//         f=1;
//     }
//     cout<<"}";
// }
// template<class T,class U>
// void _print(const unordered_map<T,U> &m){
//     cout<<"{";
//     bool f=0;
//     for(const auto &p: m){
//         if(f) cout<<", ";
//         _print(p);
//         f=1;
//     }
//     cout<<"}";
// }
// template<class T,class U>
// void _print(const map<T,U> &m){
//     cout<<"{";
//     bool f=0;
//     for(const auto &p: m){
//         if(f) cout<<", ";
//         _print(p);
//         f=1;
//     }
//     cout<<"}";
// }
// void print(){ cout<<"\n"; }
// template<class T,class... Args>
// void print(const T& a,const Args&... args){
//     _print(a);
//     if constexpr(sizeof...(args)) cout<<" ";
//     print(args...);
// }
 
// int gcd(int a, int b) {if (b == 0) return a;return gcd(b, a % b);}
// int lcm(int a, int b) {return a / gcd(a, b) * b;}
// int II(){int a;cin>>a;return a;}
// string SI(){string s;cin>>s;return s;}
// vi LII(int n){vi a(n);cin>>a;return a;}
// int rnd(int l,int r){return uniform_int_distribution<int>(l,r)(rng);}
 
// String hashing: sh/shclass, Number: numtheory, SparseTable: SparseTable, SortedList: sortl
// Segment Tree(lazy propogation): SegmentTree, Merge Sort Tree: sorttree, Trie/Treap: Tries
// binary indexed tree: BIT, Segment Tree(point updates): SegmentPoint, Convex Hull: hull
// Combinatorics: pnc, Diophantine Equations: dpheq, Graphs: graphs, Centroid Decomp.: graph_decom
// Persistent Segment Tree: perseg, FreqGraphs: bgraph, GrapthOth: graphoth, DSU: DSU, FFT:fft
// Rollback/Par DSU: rbdsu, treap: treap, graphflow(mat_match): graphflow, Persistent Seg Tree: perseg
// Segment Tree(Nodes): SegmentNode, HLD: hld, fwht: fwht
// Template : https://github.com/OmAmar106/Template-for-Competetive-Programming
 
long long ans[26]; 
int up[3000]; 
int down[3000];
uint8_t L[3000][3000];
vector<vector<tuple<uint16_t,uint16_t,uint16_t>>> d(6000);
// vector<vector<uint16_t>> d1(6000);
// vector<vector<uint8_t>> d2(6000);
int L3[3000];
int L4[3000];
int nxt[3000];
int col[3000];
int ptr[6000];
int32_t bit[26][3000];
int32_t seen[26][3000];
int timer = 0;
 
void add(int c,int p,int v,int timer,int n) {
    for (;p <= n;p+=p&-p) {
        if (seen[c][p]!=timer) {
            seen[c][p] = timer;
            bit[c][p] = 0;
        }
        bit[c][p] += v;
    }
}
 
int sum(int c, int p, int timer) {
    int res = 0;
    for (;p>0;p-=p&-p) {
        if(seen[c][p]==timer) res += bit[c][p];
    }
    return res;
}
 
void solve() {
    int n,m;
    string st;
    cin>>n>>m;
    
    for(int i=1;i<2*n;i++){
        int sz = n-abs(i-n);
        d[i].reserve(sz);
        // d1[i].reserve(sz);
        // d2[i].reserve(sz);
    }
 
    for(int i=0;i<n;i++){
        cin>>st;
        int left1 = 0;
        for(int j=0;j<n;j++){
            L[i][j] = st[j]-'A';
            int z = i-j+n;
            uint16_t ul = min(up[j] = (i && L[i][j]==L[i-1][j]) ? up[j]+1 : 1,left1 = j?(L[i][j]==L[i][j-1])*left1+1:1);
            d[z].pb({0,ul,L[i][j]});
        }
    }

    for(int i=1;i<2*n;i++) ptr[i] = d[i].size();
 
    for(int i=n-1;i>=0;i--){
        int right1 = 0;
        for(int j=n-1;j>=0;j--){
            int z = i-j+n;
            uint16_t dr = min(down[j] = (i+1<n && L[i][j]==L[i+1][j]) ? down[j]+1 : 1,right1 = j+1<n?(L[i][j]==L[i][j+1])*right1+1:1);
            get<0>(d[z][--ptr[z]]) = dr;
        }
    }
 
    int y,x,end;
    int timer=0,c;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < 2; j++) {
            x = (j==0)*i;
            y = (j!=0)*(i+1);
            int z = x-y+n;
            
            int active[26] = {};
            timer++;
            int n1 = n-max(x,y);
 
            for (int t=1; t<=n1;t++) {
                c = get<2>(d[z][t-1]);
 
                add(c,t,1,timer,n1);
                active[c]++;
 
                if ((end = x+get<0>(d[z][t-1])+1)<n) {
                    nxt[t]=(L4[end]!=timer)?-1:L3[end];
                    L4[end]=timer;
                    col[t]=c;
                    L3[end]=t;
                }
 
                if (L4[x]==timer) {
                    for (int p=L3[x];p!=-1;p=nxt[p]) {
                        add(col[p],p,-1,timer,n1);
                        active[col[p]]--;
                    }
                }
 
                ans[c] += active[c]-sum(c,max(0,t-get<1>(d[z][t-1])),timer);
                x++;
            }
        }
    }
 
    for(int i=0;i<m;i++){
        cout<<ans[i]<<'\n';
    }
 
}
 
int32_t main() {
    fastio
    int t=1;
    // cin >> t;
    while (t--) solve();
    return 0;
}
