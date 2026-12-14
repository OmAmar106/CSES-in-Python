import sys,math,cmath,random,os
from heapq import heappush,heappop
from bisect import bisect_right,bisect_left
from collections import Counter,deque,defaultdict
from itertools import permutations,combinations
from io import BytesIO, IOBase
from decimal import Decimal,getcontext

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
RANDOM = random.randrange(1,2**62)
def gcd(a,b):
    while b:
        a,b = b,a%b
    return a
def lcm(a,b):
    return a//gcd(a,b)*b
def w(x):
    return x ^ RANDOM
II = lambda : int(sys.stdin.readline().strip())
LII = lambda : list(map(int, sys.stdin.readline().split()))
MI = lambda x : x(map(int, sys.stdin.readline().split()))
SI = lambda : sys.stdin.readline().strip()
SLI = lambda : list(map(lambda x:ord(x)-97,sys.stdin.readline().strip()))
LII_1 = lambda : list(map(lambda x:int(x)-1, sys.stdin.readline().split()))
LII_C = lambda x : list(map(x, sys.stdin.readline().split()))
MATI = lambda x : [list(map(int, sys.stdin.readline().split())) for _ in range(x)]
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

def ispossible(W,H,sx,sy,tx,ty):
    if sx==tx and sy==ty:
        return False
    if H>W:
        W,H,sx,sy,tx,ty = H,W,sy,sx,ty,tx
    cs,ct = (sx+sy)&1,(tx+ty)&1
    if W*H%2:
        if cs or ct:
            return False
    elif cs==ct:
        return False
    if H==1:
        return min(sx,tx)==0 and max(sx,tx)==W-1
    elif H==2:
        return not (sx==tx and 0<sx<W-1)
    elif H==3 and W%2==0:
        bx,by,wx,wy = (sx,sy,tx,ty) if cs else (tx,ty,sx,sy)
        if bx<wx-1 or (bx<wx and (by==1 or wy==1)):
            return False
    return True

def solve():
    n,m,y1,x1,y2,x2 = LII()

    def strip(nxt,o,du,dv,W,H,sx,sy,tx,ty):
        w = W-2
        if w<1 or sx>=w or tx>=w or not ispossible(w,H,sx,sy,tx,ty):
            return False
        f(nxt,o,du,dv,w,H,sx,sy,tx,ty)
        edge = o+(w-1)*du
        for y in range(H-1):
            p = edge+y*dv
            q = p+dv
            if nxt[p]==q:
                a,d = y,1
            elif nxt[q]==p:
                a,d = y+1,-1
            else:
                continue
            b = a+d
            back,front = (0,H-1) if d>0 else (H-1,0)
            near,far = edge+du,edge+2*du
            cells = [near+i*dv for i in range(a,back-d,-d)]
            cells += [far+i*dv for i in range(back,front+d,d)]
            cells += [near+i*dv for i in range(front,b-d,-d)]
            prev = edge+a*dv
            for c in cells:
                nxt[prev] = c
                prev = c
            nxt[prev] = edge+b*dv
            return True
        return False

    def split(nxt,o,du,dv,W,H,sx,sy,tx,ty):
        for c in range(1,W):
            if (sx<c)==(tx<c):
                continue
            right = o+c*du
            for y in range(H):
                if sx<c:
                    if ispossible(c,H,sx,sy,c-1,y) and ispossible(W-c,H,0,y,tx-c,ty):
                        f(nxt,o,du,dv,c,H,sx,sy,c-1,y)
                        f(nxt,right,du,dv,W-c,H,0,y,tx-c,ty)
                        nxt[right-du+y*dv] = right+y*dv
                        return True
                else:
                    if ispossible(W-c,H,sx-c,sy,0,y) and ispossible(c,H,c-1,y,tx,ty):
                        f(nxt,right,du,dv,W-c,H,sx-c,sy,0,y)
                        f(nxt,o,du,dv,c,H,c-1,y,tx,ty)
                        nxt[right+y*dv] = right-du+y*dv
                        return True
        return False

    def f(nxt, o, du, dv, W, H, sx, sy, tx, ty):
        for k in range(4):
            fo,fu,fv,w,h,a,b,c,d = o,du,dv,W,H,sx,sy,tx,ty
            if k&2:
                fu,fv,w,h,a,b,c,d = fv,fu,h,w,b,a,d,c
            if k&1:
                fo,fu,a,c = fo+(w-1)*fu,-fu,w-1-a,w-1-c
            if strip(nxt,fo,fu,fv,w,h,a,b,c,d):
                return
        for k in range(4):
            fo,fu,fv,w,h,a,b,c,d = o,du,dv,W,H,sx,sy,tx,ty
            if k&2:
                fu,fv,w,h,a,b,c,d = fv,fu,h,w,b,a,d,c
            if k&1:
                fo,fu,a,c = fo+(w-1)*fu,-fu,w-1-a,w-1-c
            if split(nxt,fo,fu,fv,w,h,a,b,c,d):
                return
        seen = {(sx,sy)}
        path = [(sx,sy)]
        def dfs(x,y):
            if len(path)==W*H:
                return x==tx and y==ty
            if x==tx and y==ty:
                return False
            for a,b in ((x+1,y), (x-1,y), (x,y+1), (x,y-1)):
                if 0<=a<W and 0<=b<H and (a,b) not in seen:
                    seen.add((a,b))
                    path.append((a,b))
                    if dfs(a,b):
                        return True
                    seen.remove((a,b))
                    path.pop()
            return False
        dfs(sx,sy)
        for (a,b),(c,d) in zip(path, path[1:]):
            nxt[o+a*du+b*dv] = o+c*du+d*dv
    
    if not ispossible(m,n,x1-1,y1-1,x2-1,y2-1):
        print("NO")
        return
    
    nxt = [-1]*(n*m)

    f(nxt,0,1,m,m,n,x1-1,y1-1,x2-1,y2-1)

    c = (y1-1)*m+x1-1

    ans = []
    for i in range(n*m-1):
        d = nxt[c]-c
        ans.append('D' if d==m else 'U' if d==-m else 'R' if d==1 else 'L')
        c = nxt[c]

    print("YES")
    print("".join(ans))

for _ in range(II()):
    # if os.environ.get('LOCAL'):print('________________'+'Test Case : '+str(_+1)+'________________\n')
    solve()