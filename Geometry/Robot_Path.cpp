// Choose cpp when the time
// limit will for sure give tle in pypy
// #include <algorithm>
#include <bits/stdc++.h>
#include <ext/pb_ds/assoc_container.hpp>
// #include <ext/pb_ds/tree_policy.hpp>
using namespace __gnu_pbds;
using namespace std;
 
// #define INF LLONG_MAX
#define fastio ios::sync_with_stdio(false); cin.tie(nullptr); cout.tie(nullptr);
#define len(arr) arr.size()
#define f first
#define s second
#define pb push_back
// #define all(x) x.begin(), x.end()
// #define range(i, n) for (int i = 0; i < (n); ++i)
// #define rangea(i, a, b) for (int i = (a); i < (b); ++i)
// #define MOD1 998244353
// #define MOD 1000000007
// using vi = vector<int>;
// using vii = vector<vi>;
// using viii = vector<vii>;
using ll = long long;
using pi = pair<ll,ll>;
#pragma GCC optimize("O3,unroll-loops")
// #pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
// mt19937 rng(chrono::steady_clock::now().time_since_epoch().count());
 
// #ifdef LOCAL
// #define dbg(x...) cout<<"["<<#x<<"] = "; print(x);
// #else
// #define dbg(x...)
// #endif
 
template <typename T>
using ordered_multiset = tree<
    std::pair<T, int>,
    null_type,
    std::less<std::pair<T, int>>,
    rb_tree_tag,
    tree_order_statistics_node_update
>;
 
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
// template <typename T>

class SortedList {
    ordered_multiset<ll> os;
    int uid = 0;
public:
    void insert(ll x) {os.insert({x, uid++});}
    void erase_one(ll x) {os.erase(os.lower_bound({x, 0}));}
    int index(ll x) {return os.order_of_key({x, 0});}
};
 
int n;
char a;
ll b;
vector<pi> L;

void solve() {
    cin>>n;
    L.reserve(n);
    
    char prev = ' ';
    for(int i=0;i<n;i++){
        cin>>a;
        cin>>b;
        if((prev=='U' && a=='D') || (prev=='D' && a=='U') || (prev=='L' && a=='R') || (prev=='R' && a=='L')) break;
        if(a=='U') L.emplace_back(0,b);
        else if(a=='D') L.emplace_back(0,-b);
        else if(a=='R') L.emplace_back(b,0);
        else L.emplace_back(-b,0);
        prev = a;
    }

    
    vector<ll> starts;
    starts.reserve(n);

    auto f2 = [&](vector<tuple<ll,ll,ll>> &v, ll limit) {
        ll ans = 0;
        int i = 0;

        while(i < v.size()){
            int j = i;
            ll fixed = get<0>(v[i]);
            starts.clear();

            while(j < v.size() && get<0>(v[j]) == fixed){
                starts.pb(get<1>(v[j]));
                j++;
            }

            for(int p = 0; p < j-i; p++){
                ll e = get<2>(v[i+p]);
                ans += upper_bound(starts.begin(), starts.end(), e) - starts.begin() - (p+1);
                if(ans > limit) return limit+1;
            }

            i = j;
        }

        return ans;
    };
    
    auto f1 = [&](vector<tuple<ll,ll,ll>> &L2,vector<tuple<ll,ll,ll>> &L3){
        vector<tuple<ll,int,ll>> L4;
        L4.reserve(2*L3.size());
        for(auto [y,x1,x2]:L3){
            L4.emplace_back(x1,1,y);
            L4.emplace_back(x2+1,-1,y);
        }
        sort(L4.begin(),L4.end());
        int i = 0;
        ll ans = 0;
        
        SortedList sl;
        
        auto upd = [&](ll pos,int val){
            if(val==1){sl.insert(pos);}
            else{sl.erase_one(pos);}
        };
        
        for(auto [x,y1,y2]:L2){
            while(i<L4.size() && get<0>(L4[i])<=x){
                upd(get<2>(L4[i]),get<1>(L4[i]));
                i++;
            }
            ans += sl.index(y2+1)-sl.index(y1);
        }
        
        return ans;
    };
    
    auto ispossible = [&](int k){
        ll x = 0;
        ll y = 0;
        vector<tuple<ll,ll,ll>> L10;
        vector<tuple<ll,ll,ll>> L11;
        L10.reserve(k);
        L11.reserve(k);
        
        auto addline = [&](ll x,ll y1,ll y2,int ty){
            if(ty==0)L10.emplace_back(x,min(y1,y2),max(y1,y2));
            else{L11.emplace_back(x,min(y1,y2),max(y1,y2));}
        };
        
        for(int i=0;i<k;i++){
            x += L[i].f;
            y += L[i].s;
            if(L[i].f==0){
                addline(x,y-L[i].s,y,1);
            }
            else{
                addline(y,x-L[i].f,x,0);
            }
        }
        sort(L10.begin(),L10.end());
        sort(L11.begin(),L11.end());
        int z = f1(L10,L11);
        if(z>k-1){
            return false;
        }
        z += f2(L11,k-1);
        if(z>k-1){
            return false;
        }
        z += f2(L10,k-1);
        if(z>k-1){
            return false;
        }
        return z==k-1;
        // return f2(L10)+f2(L11)+f1(L10,L11)==k-1;
    };

    int start = 1;
    int end = len(L);
 
    while(start<=end){
        int mid = (start+end)>>1;
        if(ispossible(mid)){start = mid+1;}
        else{end = mid-1;}
    }
 
    ll ans = 0;
    for(int j=0;j<start-1;j++){
        ans += abs(L[j].f+L[j].s);
    }
 
    if(start==len(L)+1){
        cout<<(ans);
        return;
    }
 
    int t1 = 1*(L[start-1].f>0)-1*(L[start-1].f<0);
    int t2 = 1*(L[start-1].s>0)-1*(L[start-1].s<0);
    int start1 = start;
    start = 1;
    end = abs(L[start1-1].f+L[start1-1].s)-1;
 
    while(start<=end){
        int mid = (start+end)>>1;
        L[start1-1] = {t1*mid,t2*mid};
        if(ispossible(start1)){
            start = mid+1;
        }
        else{
            end = mid-1;
        }
    }

    cout<<(ans+start);
}
 
int32_t main() {
    fastio
    solve();
    return 0;
}
