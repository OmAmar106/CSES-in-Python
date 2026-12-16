// Choose cpp when the time
// limit will for sure give tle in pypy
#include <algorithm>
#include <bits/stdc++.h>
// #include <ext/pb_ds/assoc_container.hpp>
// #include <ext/pb_ds/tree_policy.hpp>
// using namespace __gnu_pbds;
using namespace std;

// #define INF LLONG_MAX
#define fastio ios::sync_with_stdio(false); cin.tie(nullptr); cout.tie(nullptr);
#define len(arr) arr.size()
// #define f first
// #define s second
#define pb push_back
// #define all(x) x.begin(), x.end()
// #define range(i, n) for (int i = 0; i < (n); ++i)
// #define rangea(i, a, b) for (int i = (a); i < (b); ++i)
#define int long long
// #define MOD1 998244353
// #define MOD 1000000007
using vi = vector<int>;
// using vii = vector<vi>;
// using viii = vector<vii>;
// using int = long long;
// using pi = pair<int,int>;
#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
mt19937 rng(chrono::steady_clock::now().time_since_epoch().count());

#ifdef LOCAL
#define dbg(x...) cout<<"["<<#x<<"] = "; print(x);
#else
#define dbg(x...)
#endif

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
template<typename T> istream& operator>>(istream& in, vector<T>& v) {for (auto& x : v) in >> x;return in;}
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
int II(){int a;cin>>a;return a;}
// string SI(){string s;cin>>s;return s;}
vi LII(int n){vi a(n);cin>>a;return a;}
// int rnd(int l,int r){return uniform_int_distribution<int>(l,r)(rng);}

// String hashing: sh/shclass, Number: numtheory, SparseTable: SparseTable, SortedList: sortl
// Segment Tree(lazy propogation): SegmentTree, Merge Sort Tree: sorttree, Trie/Treap: Tries
// binary indexed tree: BIT, Segment Tree(point updates): SegmentPoint, Convex Hull: hull
// Combinatorics: pnc, Diophantine Equations: dpheq, Graphs: graphs, Centroid Decomp.: graph_decom
// Persistent Segment Tree: perseg, FreqGraphs: bgraph, GrapthOth: graphoth, DSU: DSU, FFT:fft
// Rollback/Par DSU: rbdsu, treap: treap, graphflow(mat_match): graphflow, Persistent Seg Tree: perseg
// Segment Tree(Nodes): SegmentNode, HLD: hld, fwht: fwht
// Template : https://github.com/OmAmar106/Template-for-Competetive-Programming

// void f3(vi L){
//     int n = len(L);
//     unordered_map<int, int> d;
//     unordered_set<int> used;
//     uniform_int_distribution<int> dist(1, 1LL << n);
//     int k = 0, k1 = 0;
//     int t2 = 75000;
//     while (t2--) {
//         k = dist(rng);
//         if (used.count(k)) continue;
//         used.insert(k);

//         int val = 0;
//         int cur = 0;
//         bool found = false;
//         for (int j = 0; j < n; j++) {
//             if (k >> j & 1) {
//                 cur |= (1LL << j);
//                 val += L[j];
//                 auto it = d.find(val);
//                 if (it != d.end() && it->second != cur) {
//                     k = cur;
//                     k1 = it->second;
//                     found = true;
//                     break;
//                 }
//                 d[val] = cur;
//             }
//         }
//         if (found){
//             int t = k1 & k;
//             k1 ^= t;
//             k ^= t;
        
//             vector<int> ans, ans1;
//             for (int j = 0; j < n; j++) {
//                 if (k1 >> j & 1) ans.push_back(L[j]);
//                 else if (k >> j & 1) ans1.push_back(L[j]);
//             }
        
//             cout << ans.size() << "\n";
//             for (int x : ans) cout << x << " ";
//             cout << "\n";
//             cout << ans1.size() << "\n";
//             for (int x : ans1) cout << x << " ";
//             cout << "\n";
//             exit(0);
//         };
//     }
// }

void solve() {
    int n = II();
    vi L = LII(n);

    // shuffle(L.begin(),L.end(),rng);

    // f3(L);

    int z = n/2;

    vi L1;
    vi L2;

    for(int i=0;i<n;i++){
        if(i<z){
            L1.pb(L[i]);
        }
        else{
            L2.pb(L[i]);
        }
    }

    auto f2 = [&](vi &L){
        cout<<L.size()<<'\n';
        for(auto it:L){
            cout<<it<<" ";
        }
        cout<<'\n';
    };

    auto f = [&](vi &L){
        vi dp(1<<len(L),0);
        for(int i=1;i<(1<<len(L));i++){
            dp[i] = dp[i&(i-1)]+L[__builtin_ctzll(i)];
        }

        vector<pair<int,int>> d;
        // vi ans;

        for(int i=0;i<len(dp);i++){
            d.emplace_back(dp[i],i);
        }

        sort(d.begin(),d.end());

        for(int i=1;i<d.size();i++){
            if(d[i].first==d[i-1].first){
                int t1 = d[i].second;
                int t2 = d[i-1].second;
                z = t1&t2;
                t1 ^= z;
                t2 ^= z;
                vi ans1;
                vi ans2;
                for(int j=0;j<len(L);j++){
                    if(t1&(1<<j)){
                        ans1.pb(L[j]);
                    }
                    else if(t2&(1<<j)){
                        ans2.pb(L[j]);
                    }
                }
                f2(ans1);
                f2(ans2);
                exit(0);
            }
        }

        return d;
    };  

    auto d = f(L1);
    auto d1 = f(L2);

    auto f3 = [&](int mid){
        int ans = 0;
        int j = d.size()-1;
        for(int i=0;i<d1.size();i++){
            while(j>=0 && d[j].first>mid-d1[i].first){
                j -= 1;
            }
            ans += (j+1);
        }
        return ans;
    };

    int start = 1;
    int end = 0;
    for(auto it:L){
        end += it;
    }
    end /= 2;

    while(start<=end){
        int mid = (start+end)/2;
        if(f3(mid)-1>mid){
            end = mid-1;
        }
        else{
            start = mid+1;
        }
    }

    int sumi = end+1;
    // dbg(t1);
    // dbg(t2);

    vector<int> masks;
    int j = (int)d1.size()-1;
    for(int i=0;i<d.size() && len(masks)<2;i++){
        while(j>=0 && d[i].first+d1[j].first>sumi) j--;
        if(j<0) break;
        if(d[i].first+d1[j].first == sumi)masks.pb(d[i].second|(d1[j].second << len(L1)));
    }

    int com = masks[0] & masks[1];
    masks[0] ^= com;
    masks[1] ^= com;

    for(int k=0;k<2;k++){
        vi res;
        for(int j=0;j<n;j++){
            if((masks[k]>>j)&1) res.pb(L[j]);
        }
        f2(res);
    }

}

int32_t main() {
    fastio
    int t=1;
    // cin >> t;
    while (t--) solve();
    return 0;
}