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
 
int mod_exp(int base, int exp, int mod = MOD) {
    int res = 1;
    while (exp) {
        if (exp&1) res = res * base % mod;
        base = base * base % mod;
        exp /= 2;
    }
    return res;
}
 
vector<vector<int>> matmul(const vector<vector<int>> &A, const vector<vector<int>> &B) {
    int n = A.size(), m = B[0].size(), p = B.size();
    vector<vector<int>> ans(n, vector<int>(m, 0));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < m; ++j) {
            for (int k = 0; k < p; ++k) {
                ans[i][j] = (ans[i][j] + A[i][k] * B[k][j]) % MOD;
            }
        }
    }
    return ans;
}
 
vector<vector<int>> matpow(vector<vector<int>> M, int power) {
    int size = M.size();
    vector<vector<int>> result(size, vector<int>(size, 0));
    for (int i = 0; i < size; ++i) result[i][i] = 1;
    while (power) {
        if (power % 2 == 1) result = matmul(result, M);
        M = matmul(M, M);
        power /= 2;
    }
    return result;
}
 
vector<int> sieve(int n) {
    vector<int> primes;
    vector<bool> isp(n + 1, true);
    isp[0] = isp[1] = false;
    for (int i = 2; i <= n; ++i) {
        if (isp[i]) {
            primes.push_back(i);
            for (int j = i * i; j <= n; j += i) isp[j] = false;
        }
    }
    return primes;
}
 
bool is_prime(int n) {
    if (n <= 1) return false;
    if (n <= 3) return true;
    if (n % 2 == 0 || n % 3 == 0) return false;
    for (int i = 5; i * i <= n; i += 6) {
        if (n % i == 0 || n % (i + 2) == 0) return false;
    }
    return true;
}
 
vector<int> all_factors(int n) {
    vector<int> small, large;
    for (int i = 1; i * i <= n; i += (n & 1) ? 2 : 1) {
        if (n % i == 0) {
            small.push_back(i);
            if (i != n / i) large.push_back(n / i);
        }
    }
    reverse(large.begin(), large.end());
    small.insert(small.end(), large.begin(), large.end());
    return small;
}
 
vector<int> sieve_unique(int N) {
    vector<int> mini(N);
    iota(mini.begin(), mini.end(), 0);
    for (int i = 2; i < N; ++i) {
        if (mini[i] == i) {
            for (int j = 2 * i; j < N; j += i) mini[j] = i;
        }
    }
    return mini;
}
 
vector<int> prime_factors(int k, const vector<int>& Lmini) {
    vector<int> ans;
    while (k != 1) {
        ans.push_back(Lmini[k]);
        k /= Lmini[k];
    }
    return ans;
}
 
int mod_inverse(int a, int mod = MOD) {
    return mod_exp(a, mod - 2, mod);
}
 
int f[501];
int g[501];

// static constexpr helps the compiler know the value 
// at compile time, which increases the speed considerably
// without this, the code gives tle.

static constexpr int mod = MOD;

class Factorial {
public:
    Factorial(int N){
        f[0] = 1;
        for (int i = 1; i < N; i++) {
            f[i] = f[i - 1] * i % mod;
        }
        g[N - 1] = pow_mod(f[N - 1], mod - 2, mod);
        for (int i = N - 2; i >= 0; i--) {
            g[i] = g[i + 1] * (i + 1) % mod;
        }
    }
 
    int pow_mod(int a, int b, int m) {
        int res = 1;
        while (b) {
            if (b & 1) res = res * a % m;
            a = a * a % m;
            b >>= 1;
        }
        return res;
    }
 
    int fac(int n) { return f[n]; }
    int fac_inv(int n) { return g[n]; }
 
    int combi(int n, int m) {
        if (m == 0) return 1;
        return f[n] * g[m] % mod * g[n - m] % mod;
    }
 
    int permu(int n, int m) {
        if (n < m || m < 0 || n < 0) return 0;
        return f[n] * g[n - m] % mod;
    }
 
    int catalan(int n) {
        return (combi(2 * n, n) - combi(2 * n, n - 1) + mod) % mod;
    }
 
    int inv(int n) {
        return f[n - 1] * g[n] % mod;
    }
};
 
Factorial Lfac = Factorial(501);
 
int dp[501];
int scc[501];


void solve() {
    int n;
    cin>>n;
 
    // vi scc(n+1,0);
    scc[0] = 1;
 
    for(int i=1;i<=n;i++){
        int val = mod_exp(2,i*(i-1)/2);
        for(int j=i-1;j>=1;j--){
            int z = Lfac.combi(i,j);
            int y = scc[j];
            int w = mod_exp(2,(i-j)*(i-j-1)/2);
            val = (val-(((w*y)%MOD)*z%MOD)+MOD);
            val %= MOD;
        }
        scc[i] = val;
    }
 
    // dbg(scc);
    // vi dp(n+1,0);
    dp[0] = 1;
    
    for(int j=1;j<=n;j++){
        for(int i=n;i>=0;i--){
            int val = 0;
            for(int l=0;l<i;l++){
                val = (val+((dp[l]*Lfac.combi(i-1,i-l-1))%MOD)*scc[i-l])%MOD;
            }
            dp[i] = val;
        }
        cout<<(dp[n]*Lfac.fac(j))%MOD<<endl;
    }
 
}
 
int32_t main() {
    fastio
    int t=1;
    // cin >> t;
    while (t--) solve();
    return 0;
}
