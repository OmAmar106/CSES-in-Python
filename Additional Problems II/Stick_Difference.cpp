// Choose cpp when the time
// limit will for sure give tle in pypy
#include <bits/stdc++.h>
#include <ext/pb_ds/assoc_container.hpp>
#include <ext/pb_ds/tree_policy.hpp>
using namespace __gnu_pbds;
using namespace std;

#define INF LLONG_MAX
#define fastio ios::sync_with_stdio(false); cin.tie(nullptr); cout.tie(nullptr);
#define len(arr) arr.size()
#define f first
#define s second
#define pb push_back
#define all(x) x.begin(), x.end()
#define range(i, n) for (int i = 0; i < (n); ++i)
#define rangea(i, a, b) for (int i = (a); i < (b); ++i)
#define int long long
#define MOD1 998244353
#define MOD 1000000007
using vi = vector<int>;
using vii = vector<vi>;
using viii = vector<vii>;
using ll = long long;
using pi = pair<int,int>;
#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
mt19937 rng(chrono::steady_clock::now().time_since_epoch().count());

#ifdef LOCAL
#define dbg(x...) cout<<"["<<#x<<"] = "; print(x);
#else
#define dbg(x...)
#endif

template <typename T>
using ordered_multiset = tree<
    std::pair<T, int>,
    null_type,
    std::less<std::pair<T, int>>,
    rb_tree_tag,
    tree_order_statistics_node_update
>;
template<class T> bool chmin(T& a,const T& b){ if(b<a){ a=b; return 1;} return 0; }
template<class T> bool chmax(T& a,const T& b){ if(a<b){ a=b; return 1;} return 0;}
template<class T> using minpq = priority_queue<T,vector<T>,greater<T>>;
template<class T> using maxpq = priority_queue<T>;
template<typename T> istream& operator>>(istream& in, vector<T>& v) {for (auto& x : v) in >> x;return in;}
template<typename T1, typename T2> istream& operator>>(istream& in, pair<T1, T2>& p) {in >> p.first >> p.second;return in;}
template<class T> void _print(const T &x){ cout << x; }
template<class T,class U> void _print(const pair<T,U> &p){cout<<"(";_print(p.first);cout<<",";_print(p.second);cout<<")";}
template<class T>
void _print(const vector<T> &v){
    cout<<"[";bool f=0;
    for(const auto &x: v){
        if(f) cout<<", ";
        _print(x);
        f=1;
    }
    cout<<"]";
}
template<class T>
void _print(const set<T> &v){
    cout<<"{";
    bool f=0;
    for(const auto &x: v){
        if(f) cout<<", ";
        _print(x);
        f=1;
    }
    cout<<"}";
}
template<class T>
void _print(const unordered_set<T> &v){
    cout<<"{";
    bool f=0;
    for(const auto &x: v){
        if(f) cout<<", ";
        _print(x);
        f=1;
    }
    cout<<"}";
}
template<class T,class U>
void _print(const unordered_map<T,U> &m){
    cout<<"{";
    bool f=0;
    for(const auto &p: m){
        if(f) cout<<", ";
        _print(p);
        f=1;
    }
    cout<<"}";
}
template<class T,class U>
void _print(const map<T,U> &m){
    cout<<"{";
    bool f=0;
    for(const auto &p: m){
        if(f) cout<<", ";
        _print(p);
        f=1;
    }
    cout<<"}";
}
void print(){ cout<<"\n"; }
template<class T,class... Args>
void print(const T& a,const Args&... args){
    _print(a);
    if constexpr(sizeof...(args)) cout<<" ";
    print(args...);
}

int gcd(int a, int b) {if (b == 0) return a;return gcd(b, a % b);}
int lcm(int a, int b) {return a / gcd(a, b) * b;}
int II(){int a;cin>>a;return a;}
string SI(){string s;cin>>s;return s;}
vi LII(int n){vi a(n);cin>>a;return a;}
int rnd(int l,int r){return uniform_int_distribution<int>(l,r)(rng);}

// String hashing: sh/shclass, Number: numtheory, SparseTable: SparseTable, SortedList: sortl
// Segment Tree(lazy propogation): SegmentTree, Merge Sort Tree: sorttree, Trie/Treap: Tries
// binary indexed tree: BIT, Segment Tree(point updates): SegmentPoint, Convex Hull: hull
// Combinatorics: pnc, Diophantine Equations: dpheq, Graphs: graphs, Centroid Decomp.: graph_decom
// Persistent Segment Tree: perseg, FreqGraphs: bgraph, GrapthOth: graphoth, DSU: DSU, FFT:fft
// Rollback/Par DSU: rbdsu, treap: treap, graphflow(mat_match): graphflow, Persistent Seg Tree: perseg
// Segment Tree(Nodes): SegmentNode, HLD: hld, fwht: fwht
// Template : https://github.com/OmAmar106/Template-for-Competetive-Programming

class SparseTable {
public:
    int n;
    vector<vector<int>> table;

    static int func(int a, int b) {
        return min(a, b);
    }

    SparseTable(const vector<int>& arr) {
        n = arr.size();
        int log = log2(n) + 1;
        table.assign(n, vector<int>(log,0));
        build(arr);
    }

    void build(const vector<int>& arr) {
        for (int i = 0; i < n; ++i) {
            table[i][0] = arr[i];
        }
        for (int j = 1; (1 << j) <= n; ++j) {
            for (int i = 0; i + (1 << j) <= n; ++i) {
                table[i][j] = func(table[i][j - 1], table[i + (1 << (j - 1))][j - 1]);
            }
        }
    }

    int query(int L, int R) {
        int j = log2(R - L + 1);
        return func(table[L][j], table[R - (1 << j) + 1][j]);
    }
};

void solve() {
    int n,m;
    cin>>n>>m;

    vi L = LII(n);

    minpq<tuple<int,int,int>> H;
    minpq<tuple<int,int,int>> H2;

    for(auto it:L){
        H2.emplace(-it,it,1);
        H.emplace(-it,-it,1);
    }

    int mini = *min_element(L.begin(),L.end());
    vi maxi = {*max_element(L.begin(),L.end())};
    vi pref = {mini};

    for(int i=0;i<m;i++){
        auto [val,elem,div] = H.top();
        H.pop();
        val *= -1;
        elem *= -1;
        div += 1;
        mini = min(mini,elem/div);
        H.emplace(-((elem+div-1)/div),-elem,div);
        maxi.pb(-get<0>(H.top()));
        pref.push_back(mini);
    }

    // dbg(maxi);
    // dbg(pref);

    vi ans2;
    for(int i=1;i<n+m+1;i++){
        auto [v,elem,div] = H2.top();
        H2.pop();
        if(i>=n+1)ans2.pb(-v);
        if(elem/(div+1)>=1){
            H2.emplace(-((elem/(div+1))),elem,div+1);
        }
    }

    // vi ans3(ans2.begin()+n+1,ans2.end());
    // ans2 = ans3;
    // dbg(ans2)

    vi sp1(m+1);
    for(int i=0;i<m+1;i++){
        sp1[i] = maxi[i]-pref[i];
    }
    SparseTable sp = SparseTable(sp1);

    // dbg(maxi)
    // dbg(ans2)
    // dbg(sp1);

    vi fans;
    int t = -1;
    for(int i=0;i<m;i++){
        while(t+1<pref.size() && pref[t+1]>=ans2[i]){
            t += 1;
        }
        int ans = INF;
        if(t>=0){
            ans = maxi[min(t,i+1)]-ans2[i]; 
            // dbg(t,i+1,ans)
        }
        if(t<i+1){
            // dbg(t,i+1,sp.query(t+1,i+1));
            ans = min(ans,sp.query(t+1,i+1));
        }
        fans.pb(ans);
    }

    for(auto it:fans){
        cout<<it<<" ";
    }

}

int32_t main() {
    fastio
    int t=1;
    // cin >> t;
    while (t--) solve();
    return 0;
}