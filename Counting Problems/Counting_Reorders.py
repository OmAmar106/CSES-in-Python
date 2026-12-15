import sys,math,cmath,random,os
# from heapq import heappush,heappop
# from bisect import bisect_right,bisect_left
from collections import Counter,deque,defaultdict
# from itertools import permutations,combinations
from io import BytesIO, IOBase
# from decimal import Decimal,getcontext

BUFSIZE = 8192
class FastIO(IOBase):
    newlines = 0
    def __init__(self, file):
        self._file = file
        self._fd = file.fileno()
        self.buffer = BytesIO()
        self.writable = "x" in file.mode or "r" not in file.mode
        self.write = self.buffer.write if self.writable else None
    def read(self):
        while True:
            b = os.read(self._fd, max(os.fstat(self._fd).st_size, BUFSIZE))
            if not b:
                break
            ptr = self.buffer.tell()
            self.buffer.seek(0, 2), self.buffer.write(b), self.buffer.seek(ptr)
        self.newlines = 0
        return self.buffer.read()
    def readline(self):
        while self.newlines == 0:
            b = os.read(self._fd, max(os.fstat(self._fd).st_size, BUFSIZE))
            self.newlines = b.count(b"\n") + (not b)
            ptr = self.buffer.tell()
            self.buffer.seek(0, 2), self.buffer.write(b), self.buffer.seek(ptr)
        self.newlines -= 1
        return self.buffer.readline()
    def flush(self):
        if self.writable:
            os.write(self._fd, self.buffer.getvalue())
            self.buffer.truncate(0), self.buffer.seek(0)
class IOWrapper(IOBase):
    def __init__(self, file):
        self.buffer = FastIO(file)
        self.flush = self.buffer.flush
        self.writable = self.buffer.writable
        self.write = lambda s: self.buffer.write(s.encode("ascii"))
        self.read = lambda: self.buffer.read().decode("ascii")
        self.readline = lambda: self.buffer.readline().decode("ascii")
sys.stdin, sys.stdout = IOWrapper(sys.stdin), IOWrapper(sys.stdout)

# functions #
# MOD = 998244353
MOD = 10**9 + 7
# RANDOM = random.randrange(1,2**62)
# def gcd(a,b):
#     while b:
#         a,b = b,a%b
#     return a
# def lcm(a,b):
#     return a//gcd(a,b)*b
# def w(x):
#     return x ^ RANDOM
# II = lambda : int(sys.stdin.readline().strip())
# LII = lambda : list(map(int, sys.stdin.readline().split()))
# MI = lambda x : x(map(int, sys.stdin.readline().split()))
# SI = lambda : sys.stdin.readline().strip()
SLI = lambda : list(map(lambda x:ord(x),sys.stdin.readline().strip()))
# LII_1 = lambda : list(map(lambda x:int(x)-1, sys.stdin.readline().split()))
# LII_C = lambda x : list(map(x, sys.stdin.readline().split()))
# MATI = lambda x : [list(map(int, sys.stdin.readline().split())) for _ in range(x)]
##

#String hashing: shclass, fenwick sortedlist: fsortl, Number: numtheory/numrare/numfast/numrare2, Treap: treap
#Bucket sortedlist: bsortl, bootstrap: bootstrap, Trie: tries, Segment Tree(lp): SegmentOther, SparseTable: SparseTable
#binary indexed tree: BIT, Segment Tree(point updates): SegmentPoint, Convex Hull: hull, BitArray: bitarray
#Combinatorics: pnc, Diophantine Equations: dpheq, DSU: DSU, Geometry: Geometry, FFT: fft, XOR_dict: xdict
#Persistent Segment Tree: perseg, Binary Trie: b_trie, HLD: hld, String funcs: sf, DynamicConnectivity: odc
#Graph1(axtree,bl): graphadv, Graph2(khn,sat,scc): 2sat, Graph3(fltn,bprt): graphflatten, Graph4(ep,tp,fw,bmf): graphoth
#Graph5(djik,bfs,dfs): graph, Graph6(dfsin): dfsin, utils: utils, Persistent DSU: perdsu, Merge Sort Tree: sorttree
#2-D BIT: 2DBIT, MonoDeque: mono, matrix: nummat, Suffix/KMPAutomaton: sautomaton, SquareRtDecomp: sqrt
#Grapth7(bridges): graph_dmgt, FWHT(^,|,&): fwht, Graph8(centr_decom): graph_decom, DpOptimize(knth,dnc): dpopt
#2D-SegmentTree: seg2d, MaxFlow(MinCut,Dinic,HLPP): graphflow, MaxMatching(Kuhn,Hopcroft): graphmatch
#Segment Tree(Node): SegmentNode, mcmf: mcmf, pref2d: pref2d, RecSegTree: SegmentTreeRec, AVL sortedlist: asortl
#bwt: bwt, linalg: linalg, LCT: lct, Rollback/Par DSU: rbdsu, rsk: rsk
#Template : https://github.com/OmAmar106/Template-for-Competetive-Programming
#if os.environ.get('LOCAL'):sys.stdin = open(r'input.txt', 'r');sys.stdout = sys.stderr = open(r'output.txt','w')
#if os.environ.get('LOCAL'):import hashlib;print('Hash Value :',hashlib.md5(open(__file__, 'rb').read()).hexdigest());

# def derangements(n):
#     # Number of permutations of n objects where no object appears in its original position
#     return int(math.factorial(n)/math.e+0.5)

# def precompute_stirling_1(n,MOD):
#     # number of permutations of first n elements that has exactly k cycles
#     dp = [[0]*(n+1) for _ in range(n+1)]
#     dp[0][0] = 1
#     for i in range(1,n+1):
#         for j in range(1,i+1):
#             dp[i][j] = (dp[i-1][j-1]+(i-1)*dp[i-1][j])%MOD
#     return dp

# def precompute_stirling_2(n,MOD=MOD):
#     # stirling[n][k] = No of ways to partition n elements into k non-empty subsets
#     stirling = [[0]*(n+1) for i in range(n+1)]
#     stirling[0][0] = 1
#     for i in range(1,n+1):
#         for j in range(1,i+1):
#             stirling[i][j] = (j*stirling[i-1][j]+stirling[i-1][j-1])%MOD
#     return stirling

# def partition(n,k):
#     # Ways to partition n into k or fewer parts of size 1 or greater
#     # add dp[(n,k)] and memoize it if using it.
#     if n<0 or (k<1 and n>0):return 0
#     if n==0:return 1
#     return 1 if n==1 else partition(n,k-1)+partition(n-k,k)

# def eularian_number(n):
#     # eularian number (n,k) ->
#     # permutation of length n with k ascents or k descents or k excedances
#     # ascents -> p[i]<p[i+1]
#     # descents -> p[i]>p[i+1]
#     # excedances -> p[i]>i
#     A = [[0]*(n+1) for i in range(n+1)]
#     A[0][0] = 1

#     for i in range(1,n+1):
#         for j in range(i):
#             A[i][j] = ((j+1)*A[i-1][j]+(i-j)*A[i-1][j-1])%MOD
#     return A

# def eularian(n):
#     # eularian number (n,k) ->
#     # permutation of length n with k ascents or k descents or k excedances
#     # ascents -> p[i]<p[i+1]
#     # descents -> p[i]>p[i+1]
#     # excedances -> p[i]>i
#     A = [[0]*(n+1) for i in range(n+1)]
#     A[0][0] = 1
#     for i in range(1,n+1):
#         for j in range(i):
#             A[i][j] = ((j+1)*A[i-1][j]+(i-j)*A[i-1][j-1])%MOD
#     return A

# def cayley(n,k=1):
#     # number of labelled forest with k components and n nodes
#     # such that the first k vertices are in different components
#     return k*pow(n,n-k-1,MOD)

class Factorial:
    def __init__(self, N, mod):
        # assert(N<mod)
        self.mod = mod
        self.f = [1 for _ in range(N)]
        self.g = [1 for _ in range(N)]
        for i in range(1, N):
            self.f[i] = self.f[i - 1] * i % self.mod
        self.g[-1] = pow(self.f[-1], mod - 2, mod)
        for i in range(N - 2, -1, -1):
            self.g[i] = self.g[i + 1] * (i + 1) % self.mod
    def combi(self, n, m):
        return self.f[n] * self.g[m] % self.mod * self.g[n - m] % self.mod

Lfac = Factorial(5001,MOD)

"""

Inclusion Exclusion 

f(X) -> number of orderings in which, we have >= x positions with a[i]==a[i+1]

ans = f(0)-f(1)+f(2)....

f(X) -> 

dp[i][j] -> i characters at max j blocks

dp[j] -> all characterrs and j blocks

ans = dp[0]-dp[1]+dp[2]....

"""

def solve():
    # n = II()
    # L = LII()
    st = SLI()

    d = Counter(st)
    dp = [0]*(len(st)+1)
    dp[0] = 1

    for t in d.values():

        vals = [Lfac.combi(t-1,i) for i in range(0,t)]

        for j in range(len(st),-1,-1):
            val = 0
            for k in range(1,min(t+1,j+1)):
                # val += dp[j-k]*(Lfac.beggar(k,t-k)*Lfac.combi(j,k))
                val += dp[j-k]*vals[k-1]*Lfac.combi(j,k)
            dp[j] = val%MOD
        # dp = newdp

    # print(dp)

    ans = 0
    n = len(st)
    for i in range(len(dp)):
        ans += (dp[i] if ((n-i)%2==0) else -dp[i])

    print(ans%MOD)


solve()