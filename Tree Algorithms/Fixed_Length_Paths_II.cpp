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

int ctz(int x) { return __builtin_ctz(x); }

pair<vector<vector<int>>, int> shallowest_decomposition_tree(const vector<vector<int>>& graph, int root = 0) {
    int n = graph.size();
    vector<int> forbidden(n, 0);
    vector<vector<int>> decomposition_tree(n);
    vector<vector<int>> stacks(32);

    auto extract_chain = [&](int labels, int u) {
        while (labels) {
            int label = 31 - __builtin_clz(labels);
            labels ^= (1 << label);
            int v = stacks[label].back();
            stacks[label].pop_back();
            decomposition_tree[u].push_back(v);
            u = v;
        }
    };

    vector<int> dfs;
    dfs.push_back(root);

    while (!dfs.empty()) {
        int u = dfs.back(); dfs.pop_back();
        if (u >= 0) {
            forbidden[u] = -1;
            dfs.push_back(~u);
            for (int v : graph[u])
                if (!forbidden[v]) dfs.push_back(v);
        } else {
            u = ~u;
            int forbidden_once = 0, forbidden_twice = 0;
            for (int v : graph[u]) {
                forbidden_twice |= forbidden_once & (forbidden[v] + 1);
                forbidden_once |= forbidden[v] + 1;
            }
            forbidden[u] = forbidden_once | ((1 << (32 - __builtin_clz(forbidden_twice))) - 1);
            int label_u = ctz(forbidden[u] + 1);
            stacks[label_u].push_back(u);
            for (int v : graph[u])
                extract_chain((forbidden[v] + 1) & ((1 << label_u) - 1), u);
        }
    }

    int max_label = 31 - __builtin_clz(forbidden[root] + 1);
    int decomposition_root = stacks[max_label].back();
    stacks[max_label].pop_back();
    extract_chain((forbidden[root] + 1) & ((1 << max_label) - 1), decomposition_root);

    return {decomposition_tree, decomposition_root};
}

class BIT {
public:
    int n;
    vector<int> bit;

    BIT(int n) {
        this->n = n;
        bit.resize(n,0);
    }

    void update(int idx, int x) {
        while (idx < n) {
            bit[idx] += x;
            idx |= idx + 1;
        }
    }

    int query(int end) {
        end = min(end,(ll)bit.size());
        int x = 0;
        while (end > 0) {
            x += bit[end - 1];
            end &= end - 1;
        }
        return x;
    }

    int findkth(int k) {
        int idx = -1;
        for (int d = 63 - __builtin_clzll(n); d >= 0; --d) {
            int right_idx = idx + (1LL << d);
            if (right_idx < n && k >= bit[right_idx]) {
                idx = right_idx;
                k -= bit[idx];
            }
        }
        return idx + 1;
    }
};

void solve() {
    int n,k1,k2;
    int u,v;
    cin>>n>>k1>>k2;

    vii d(n);

    for(int i=0;i<n-1;i++){
        cin>>u>>v;
        u--;v--;
        d[u].pb(v);
        d[v].pb(u);
    }

    auto [tree,root] = shallowest_decomposition_tree(d);
    // dbg(tree)

    vector<bool> dead(n,false);
    vi st = {root};

    int ans = 0;

    auto f = [&](int start){
        
        int y = 0;
        vector<tuple<int,int,int>> st1 = {};
        for(auto j:d[start]){
            if(!dead[j])
            st1.emplace_back(j,1,start);
        }
        while(!st1.empty()){
            auto [start,dist1,prev] = st1.back();
            y = max(y,dist1);
            st1.pop_back();
            for(auto j:d[start]){
                if(!dead[j] && j!=prev){
                    st1.emplace_back(j,dist1+1,start);
                }
            }
        }
        
        BIT bit = BIT(y+1);

        int ans = 0;
        bit.update(0,1);

        for(auto j:d[start]){
            if(dead[j]){continue;}
            st1.emplace_back(j,1,start);
            vi d8;
            while(!st1.empty()){
                auto [start,dist1,prev] = st1.back();
                d8.pb(dist1);
                st1.pop_back();
                for(auto j:d[start]){
                    if(!dead[j] && j!=prev){
                        st1.emplace_back(j,dist1+1,start);
                    }
                }
            }
            for(auto it:d8){
                ans += (bit.query(k2-it+1)-bit.query(k1-it));
            }
            for(auto it:d8){
                bit.update(it,1);
            }
        }
        

        return ans;
    };

    while(!st.empty()){
        int start = st.back();
        dead[start] = true;
        st.pop_back();
        ans += f(start);
        // print(start,f(start));
        for(auto j:tree[start]){
            st.pb(j);
        }
    }

    print(ans);

}

int32_t main() {
    fastio
    int t=1;
    // cin >> t;
    while (t--) solve();
    return 0;
}