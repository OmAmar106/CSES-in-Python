import sys
# import sys,math,cmath,random,os
# from heapq import heappush,heappop
# from bisect import bisect_right,bisect_left
# from collections import Counter,deque,defaultdict
# from itertools import permutations,combinations
# from io import BytesIO, IOBase
# from decimal import Decimal,getcontext

# BUFSIZE = 8192
# class FastIO(IOBase):
#     newlines = 0
#     def __init__(self, file):
#         self._file = file
#         self._fd = file.fileno()
#         self.buffer = BytesIO()
#         self.writable = "x" in file.mode or "r" not in file.mode
#         self.write = self.buffer.write if self.writable else None
#     def read(self):
#         while True:
#             b = os.read(self._fd, max(os.fstat(self._fd).st_size, BUFSIZE))
#             if not b:
#                 break
#             ptr = self.buffer.tell()
#             self.buffer.seek(0, 2), self.buffer.write(b), self.buffer.seek(ptr)
#         self.newlines = 0
#         return self.buffer.read()
#     def readline(self):
#         while self.newlines == 0:
#             b = os.read(self._fd, max(os.fstat(self._fd).st_size, BUFSIZE))
#             self.newlines = b.count(b"\n") + (not b)
#             ptr = self.buffer.tell()
#             self.buffer.seek(0, 2), self.buffer.write(b), self.buffer.seek(ptr)
#         self.newlines -= 1
#         return self.buffer.readline()
#     def flush(self):
#         if self.writable:
#             os.write(self._fd, self.buffer.getvalue())
#             self.buffer.truncate(0), self.buffer.seek(0)
# class IOWrapper(IOBase):
#     def __init__(self, file):
#         self.buffer = FastIO(file)
#         self.flush = self.buffer.flush
#         self.writable = self.buffer.writable
#         self.write = lambda s: self.buffer.write(s.encode("ascii"))
#         self.read = lambda: self.buffer.read().decode("ascii")
#         self.readline = lambda: self.buffer.readline().decode("ascii")
# sys.stdin, sys.stdout = IOWrapper(sys.stdin), IOWrapper(sys.stdout)

# functions #
# MOD = 998244353
# MOD = 10**9 + 7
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
# SLI = lambda : list(map(lambda x:ord(x)-97,sys.stdin.readline().strip()))
# LII_1 = lambda : list(map(lambda x:int(x)-1, sys.stdin.readline().split()))
# LII_C = lambda x : list(map(x, sys.stdin.readline().split()))
# MATI = lambda x : [list(map(int, sys.stdin.readline().split())) for _ in range(x)]
##

#String hashing: shclass, fenwick sortedlist: fsortl, Number: numtheory/numrare/numfast, SparseTable: SparseTable
#Bucket sortedlist: bsortl, bootstrap: bootstrap, Trie: tries, Segment Tree(lp): SegmentOther, Treap: treap
#binary indexed tree: BIT, Segment Tree(point updates): SegmentPoint, Convex Hull: hull, BitArray: bitarray
#Combinatorics: pnc, Diophantine Equations: dpheq, DSU: DSU, Geometry: Geometry, FFT: fft, XOR_dict: xdict
#Persistent Segment Tree: perseg, Binary Trie: b_trie, HLD: hld, String funcs: sf, DynamicConnectivity: odc
#Graph1(axtree,bl): graphadv, Graph2(khn,sat,scc): 2sat, Graph3(fltn,bprt): graphflatten, Graph4(ep,tp,fw,bmf): graphoth
#Graph5(djik,bfs1,dfs): graph, Graph6(dfsin): dfsin, utils: utils, Persistent DSU: perdsu, Merge Sort Tree: sorttree
#2-D BIT: 2DBIT, MonoDeque: mono, matrix: nummat, Suffix/KMPAutomaton: sautomaton, SquareRtDecomp: sqrt
#Grapth7(bridges): graph_dmgt, FWHT(^,|,&): fwht, Graph8(centr_decom): graph_decom, DpOptimize(knth,dnc): dpopt
#2D-SegmentTree: seg2d, MaxFlow(MinCut,Dinic,HLPP): graphflow, MaxMatching(Kuhn,Hopcroft): graphmatch
#Segment Tree(Node): SegmentNode, mcmf: mcmf, pref2d: pref2d, RecSegTree: SegmentTreeRec, AVL sortedlist: asortl
#bwt: bwt, linalg: linalg, LCT: lct, Rollback/Par DSU: rbdsu
#Template : https://github.com/OmAmar106/Template-for-Competetive-Programming
#if os.environ.get('LOCAL'):sys.stdin = open(r'input.txt', 'r');sys.stdout = sys.stderr = open(r'output.txt','w')
#if os.environ.get('LOCAL'):import hashlib;print('Hash Value :',hashlib.md5(open(__file__, 'rb').read()).hexdigest());

import gc
gc.disable()

def build_lca(graph,root):
    n = len(graph)
    depth = [0]*n
    first = [-1]*n
    dfs = [root]
    first[root] = 0
    stack = [(root,-1,0)]
    while stack:
        u,p,i = stack[-1]
        if i<len(graph[u]):
            v = graph[u][i]
            stack[-1] = (u,p,i+1)
            if v==p:
                continue
            depth[v] = depth[u]+1
            first[v] = len(dfs)
            dfs.append(v)
            stack.append((v,u,0))
        else:
            stack.pop()
            if stack:
                dfs.append(stack[-1][0])
    m = len(dfs)
    st = [dfs]
    j = 1
    while (1<<j)<=m:
        prev = st[-1]
        half = 1<<(j-1)
        length = m-(1<<j)+1
        cur = [0]*length
        for i in range(length):
            a = prev[i]
            b = prev[i+half]
            cur[i] = a if depth[a]<=depth[b] else b
        st.append(cur)
        j += 1
    return depth,first,st
def distance(a, b):
    l = first[a]
    r = first[b]
    if l > r:
        l,r = r,l
    k = (r-l+1).bit_length()-1
    x = paren[k][l]
    y = paren[k][r-(1<<k)+1]
    z = x if depth[x]<=depth[y] else y
    return depth[a]+depth[b]-2*depth[z],z

# depth = [-1]*(200000)
par2 = [-1]*(200000)
# par3 = [-1]*(200001)
par = [-1]*(200000)
# paren = []

# def solve():
it = iter(map(int, sys.stdin.buffer.read().split()))

n = next(it)
q = next(it)
L = [next(it) for _ in range(n)]

d = [[] for _ in range(n)]
for _ in range(n-1):
    u = next(it)-1
    v = next(it)-1
    d[u].append(v)
    d[v].append(u)

# total number of nodes in 
# the connected components having all the nods
# and if i add u to v path
# how many extra nodes that would be
# i need to add 2* that
# and then substract distance from u to v 

bfs1 = L[:]
f = sum(L)

gr = d
n = len(gr)
visited = [False]*n
stack = [0]
while stack:
    start = stack[-1]
    if not visited[start]:
        visited[start] = True
        for child in gr[start]:
            if child!=par[start]:
                par[child] = start
                stack.append(child)
    else:
        stack.pop()
        for child in gr[start]:
            if child!=par[start]:
                # perform the post rec operations here
                L[start] += L[child]
                bfs1[start] |= 1*(0<L[child]<f)
        if L[start]==f:
            break

# print(bfs1)
bfs = [i for i in range(len(bfs1)) if bfs1[i]==1]
dist = [0 if bfs1[i]==1 else -1 for i in range(n)]
ans = 2*len(bfs)-2
# binary_lift(d,root=bfs[0])
depth,first,paren = build_lca(d,bfs[0])

for i in bfs:
    for j in d[i]:
        if dist[j]==-1:
            bfs.append(j)
            par2[j] = par2[i]
            dist[j] = dist[i]+1


fans = [-1]*q
for i in range(q):
    # u,v = LII_1()
    u = next(it)-1
    v = next(it)-1
    x,y = distance(u,v)
    fans[i] = (ans-x+2*(dist[u]+dist[v]-dist[y]*(par2[u]==par2[v])))

print('\n'.join(map(str,fans)))
    #L1 = LII()
    #st = SI()
# solve()