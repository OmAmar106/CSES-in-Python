import sys,math,cmath,random,os
# from heapq import heappush,heappop
# from bisect import bisect_right,bisect_left
# from collections import Counter,deque,defaultdict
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
#Graph5(djik,bfs,dfs): graph, Graph6(dfsin): dfsin, utils: utils, Persistent DSU: perdsu, Merge Sort Tree: sorttree
#2-D BIT: 2DBIT, MonoDeque: mono, matrix: nummat, Suffix/KMPAutomaton: sautomaton, SquareRtDecomp: sqrt
#Grapth7(bridges): graph_dmgt, FWHT(^,|,&): fwht, Graph8(centr_decom): graph_decom, DpOptimize(knth,dnc): dpopt
#2D-SegmentTree: seg2d, MaxFlow(MinCut,Dinic,HLPP): graphflow, MaxMatching(Kuhn,Hopcroft): graphmatch
#Segment Tree(Node): SegmentNode, mcmf: mcmf, pref2d: pref2d, RecSegTree: SegmentTreeRec, AVL sortedlist: asortl
#bwt: bwt, linalg: linalg, LCT: lct, Rollback/Par DSU: rbdsu
#Template : https://github.com/OmAmar106/Template-for-Competetive-Programming
#if os.environ.get('LOCAL'):sys.stdin = open(r'input.txt', 'r');sys.stdout = sys.stderr = open(r'output.txt','w')
#if os.environ.get('LOCAL'):import hashlib;print('Hash Value :',hashlib.md5(open(__file__, 'rb').read()).hexdigest());
 
# from typing import Generic, Iterable, Iterator, List, Tuple, TypeVar, Optional
# T = TypeVar('T')
# class SortedList(Generic[T]):
#     BUCKET_RATIO = 16
#     SPLIT_RATIO = 24
#     def __init__(self, a: Iterable[T] = []) -> None:
#         a = list(a)
#         n = self.size = len(a)
#         if any(a[i] > a[i + 1] for i in range(n - 1)):
#             a.sort()
#         num_bucket = int(math.ceil(math.sqrt(n / self.BUCKET_RATIO)))
#         self.a = [a[n * i // num_bucket : n * (i + 1) // num_bucket] for i in range(num_bucket)]
#     def __iter__(self) -> Iterator[T]:
#         for i in self.a:
#             for j in i: yield j
#     def __reversed__(self) -> Iterator[T]:
#         for i in reversed(self.a):
#             for j in reversed(i): yield j
#     def __eq__(self, other) -> bool:return list(self) == list(other)
#     def __len__(self) -> int:return self.size
#     def __repr__(self) -> str:return "SortedMultiset" + str(self.a)
#     def __str__(self) -> str:
#         s = str(list(self))
#         return "{" + s[1 : len(s) - 1] + "}"
#     def _position(self, x: T) -> Tuple[List[T], int, int]:
#         for i, a in enumerate(self.a):
#             if x <= a[-1]: break
#         return (a, i, bisect_left(a, x))
#     def __contains__(self, x: T) -> bool:
#         if self.size == 0: return False
#         a, _, i = self._position(x)
#         return i != len(a) and a[i] == x
#     def count(self, x: T) -> int:return self.index_right(x) - self.index(x)
#     def add(self,x):return self.insert(x)
#     def insert(self, x: T) -> None:
#         if self.size == 0:
#             self.a = [[x]]
#             self.size = 1
#             return
#         a, b, i = self._position(x)
#         a.insert(i, x)
#         self.size += 1
#         if len(a) > len(self.a) * self.SPLIT_RATIO:
#             mid = len(a) >> 1
#             self.a[b:b+1] = [a[:mid], a[mid:]]
#     def _pop(self, a: List[T], b: int, i: int) -> T:
#         ans = a.pop(i)
#         self.size -= 1
#         if not a: del self.a[b]
#         return ans
#     def remove(self, x: T) -> bool:
#         if self.size == 0: return False
#         a, b, i = self._position(x)
#         if i == len(a) or a[i] != x: return False
#         self._pop(a, b, i)
#         return True
#     def lt(self, x: T) -> Optional[T]:
#         for a in reversed(self.a):
#             if a[0] < x:
#                 return a[bisect_left(a, x) - 1]
#     def le(self, x: T) -> Optional[T]:
#         for a in reversed(self.a):
#             if a[0] <= x:
#                 return a[bisect_right(a, x) - 1]
#     def gt(self, x: T) -> Optional[T]:
#         for a in self.a:
#             if a[-1] > x:
#                 return a[bisect_right(a, x)]
#     def ge(self, x: T) -> Optional[T]:
#         for a in self.a:
#             if a[-1] >= x:
#                 return a[bisect_left(a, x)]
#     def __getitem__(self, i: int) -> T:
#         if i < 0:
#             for a in reversed(self.a):
#                 i += len(a)
#                 if i >= 0: return a[i]
#         else:
#             for a in self.a:
#                 if i < len(a): return a[i]
#                 i -= len(a)
#         raise IndexError
#     def pop(self, i: int = -1) -> T:
#         if i < 0:
#             for b, a in enumerate(reversed(self.a)):
#                 i += len(a)
#                 if i >= 0: return self._pop(a, ~b, i)
#         else:
#             for b, a in enumerate(self.a):
#                 if i < len(a): return self._pop(a, b, i)
#                 i -= len(a)
#         raise IndexError
#     def bisect_left(self,x):return self.index(x)
#     def index(self, x: T) -> int:
#         ans = 0
#         for a in self.a:
#             if a[-1] >= x:
#                 return ans + bisect_left(a, x)
#             ans += len(a)
#         return ans
#     def bisect_right(self,x):return self.index_right(x)
#     def index_right(self, x: T) -> int:
#         ans = 0
#         for a in self.a:
#             if a[-1] > x:
#                 return ans + bisect_right(a, x)
#             ans += len(a)
#         return ans
#     def find_closest(self, k: T) -> Optional[T]:
#         if self.size == 0:return None
#         ltk = self.le(k);gtk = self.ge(k)
#         if ltk is None:return gtk
#         if gtk is None:return ltk
#         return ltk if abs(k-ltk)<=abs(k-gtk) else gtk
 
import gc
gc.disable()

class FastSortedList:
    def __init__(self, n):
        self.n = n
        self.size = 0
        self.s0 = [0]*((n >> 6) + 2)
        self.s1 = [0]*((n >> 12) + 2)
        self.s2 = [0]
    def add(self, x):
        j = x >> 6
        self.s0[j] |= 1 << (x & 63)
        k = j >> 6
        self.s1[k] |= 1 << (j & 63)
        self.s2[0] |= 1 << k
    def remove(self, x):
        s0 = self.s0
        j = x >> 6
        s0[j] &= ~(1 << (x & 63))
        if not s0[j]:
            k = j >> 6
            s1 = self.s1
            s1[k] &= ~(1 << (j & 63))
            if not s1[k]:
                self.s2[0] &= ~(1 << k)
    def ge(self, i):
        s0 = self.s0; s1 = self.s1
        w = s0[i >> 6] >> (i & 63)
        if w: return i + (w & -w).bit_length() - 1
        j = (i >> 6) + 1
        w = s1[j >> 6] >> (j & 63)
        if w:
            j += (w & -w).bit_length() - 1
            x = s0[j]
            return (j << 6) + (x & -x).bit_length() - 1
        k = (j >> 6) + 1
        w = self.s2[0] >> k
        if w:
            k += (w & -w).bit_length() - 1
            x = s1[k]
            j = (k << 6) + (x & -x).bit_length() - 1
            x = s0[j]
            return (j << 6) + (x & -x).bit_length() - 1
        return None
    def le(self, i):
        s0 = self.s0; s1 = self.s1
        w = s0[i >> 6] & ((2 << (i & 63)) - 1)
        if w: return (i & ~63) + w.bit_length() - 1
        j = (i >> 6) - 1
        if j < 0: return None
        w = s1[j >> 6] & ((2 << (j & 63)) - 1)
        if w:
            j = (j & ~63) + w.bit_length() - 1
            return (j << 6) + s0[j].bit_length() - 1
        k = (j >> 6) - 1
        if k < 0: return None
        w = self.s2[0] & ((2 << k) - 1)
        if w:
            k = w.bit_length() - 1
            j = (k << 6) + s1[k].bit_length() - 1
            return (j << 6) + s0[j].bit_length() - 1
        return None
 
"""
 
Maintain a seg tree of which node has been assigned which color
then query the nodes in that range and what color they have been 
assigned, and the remaining node in the range will be assigned the same color
and removed from the sorted list
and our original node will be given the opposite color
 
for every node we will check the range l,r
r can increase or decrease, but l will only increase
 
so this sh9ould work, if the restriction of l always increasing was not 
present, this wouldn't have worked
 
"""
 
class DSU:
    def __init__(self,n):
        self.parent = [i for i in range(n)]
        self.size = [1]*n
        self.con = [0]*n
    def find(self,x):
        x1 = x
        val = 0
        while self.parent[x1]!=x1:
            val ^= self.con[x1]
            x1 = self.parent[x1]
        while self.parent[x]!=x:
            old = self.con[x]
            self.con[x] = val
            val ^= old
            oldx = x
            x = self.parent[x]
            self.parent[oldx] = x1
        return x
    def union(self,x,y,diff):
        z = x;z1 = y
        x = self.find(x)
        y = self.find(y)
        diff ^= self.con[z]
        diff ^= self.con[z1]
        if x!=y:
            if self.size[x]>self.size[y]:
                x,y = y,x
            self.size[y] += self.size[x]
            self.parent[x] = y
            self.con[x] = diff
            return True
        return self.con[x]^self.con[y]==diff
 
def solve():
    data = sys.stdin.buffer.read().split()
    n = int(data[0]); L = list(map(int, data[1:1+n]))
 
    pref = L[:]
    for i in range(len(pref)-2,-1,-1):
        pref[i] = min(pref[i],pref[i+1])
 
    ds = DSU(n)
 
    sl1 = FastSortedList(n)
    sl2 = FastSortedList(n)
 
    for i in range(n):
        z = sl1.ge(pref[i]+1)
        if z is not None and z<L[i] and not ds.union(L[i]-1,z-1,1):
            print("IMPOSSIBLE")
            return
        
        z2 = sl2.ge(pref[i]+1)
        while z2 is not None and z2<=L[i]:
            if not ds.union(L[i]-1,z2-1,1):
                print("IMPOSSIBLE")
                return
 
            k2 = sl1.le(z2-1)
            if k2 is not None and k2>pref[i] and not ds.union(L[i]-1,k2-1,1):
                print("IMPOSSIBLE")
                return
            sl2.remove(z2)
            z2 = sl2.ge(z2)
 
        if z2 is not None:
            k2 = sl1.le(L[i]-1)
            if k2 is not None and k2>pref[i] and not ds.union(L[i]-1,k2-1,1):
                print("IMPOSSIBLE")
                return
        
        sl2.add(L[i])
        sl1.add(L[i])
 
    for i in range(n):
        ds.find(i)
 
    print(' '.join(map(str,[2-ds.con[L[i]-1] for i in range(len(L))])))
 
    # seg = SegmentTree([-1]*(n+1))
    # L1 = []
 
    # for i in range(len(L)-1,-1,-1):
    #     k = seg.query(0,L[i])
    #     L1.append((k if k!=-1 else i))
    #     seg[L[i]] = i
 
    # L1.reverse()
    # # print(L1)
 
    # d = [[] for i in range(n)]
 
    # def medge(u,v):
    #     d[u].append(v)
    #     d[v].append(u)
 
    # for every component, i only need the min element
 
    # ranges = SortedList()
 
    # notas = SortedList()
    # seg = SegmentTree(n+1)
 
    # for i in range(len(L)):
 
    #     mini,maxi = seg.query(pref[i]+1,L[i])
    #     # if L[i]==6:
    #     #     print(seg)
    #     # print(pref[i]+1,L[i])
    #     if mini==0 and maxi==0:
    #         # random color assign 
    #         t = notas.bisect_left(pref[i]+1)
    #         if t<len(notas) and notas[t]<L[i]:
    #             while t<len(notas) and notas[t]<L[i]:
    #                 seg[notas.pop(t)] = -1
    #             seg[L[i]] = 1
    #         else:
    #             notas.add(L[i])
    #     elif mini==-1 and maxi==0:
    #         t = notas.bisect_left(pref[i]+1)
    #         while t<len(notas) and notas[t]<L[i]:
    #             seg[notas.pop(t)] = -1
    #         seg[L[i]] = 1
    #     elif mini==0 and maxi==1:
    #         t = notas.bisect_left(pref[i]+1)
    #         while t<len(notas) and notas[t]<L[i]:
    #             seg[notas.pop(t)] = 1
    #         seg[L[i]] = -1
    #         # print(L[i])
    #     else:
    #         print("IMPOSSIBLE")
    #         return
    #     # print(seg)  
 
    # # print(seg)
    # while notas:
    #     seg[notas.pop()] = 1
 
    # d = {}
    # for i in range(len(L)):
    #     d[L[i]] = i
 
    # ans = [2]*n
 
    # for i in range(1,n+1):
    #     x,y = seg.query(i,i+1)
    #     if x==0:
    #         ans[d[i]] = 1
 
    # print(*ans)
 
        # for j in range(i-1,-1,-1):
        #     if L[i]>L[j]>pref[i]:
        #         medge(i,j)
 
    # print(d)
 
    # color = [-1]*n
    # for i in range(n):
    #     if color[i]==-1:
    #         st = [i]
    #         color[i] = 0
    #         while st:
    #             start = st.pop()
    #             for j in d[start]:
    #                 if color[j]==-1:
    #                     color[j] = color[start]^1
    #                     st.append(j)
    #                 elif color[j]!=color[start]^1:
    #                     print("IMPOSSIBLE")
    #                     return
 
    # print(' '.join(map(lambda x:str(x+1),color)))
 
    #L1 = LII() 
    #st = SI()
solve()
