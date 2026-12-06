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

LII = lambda : list(map(int, sys.stdin.readline().split()))

import gc
gc.disable()

def solve():
    n,m = LII()
 
    d = [[] for i in range(n)]
    revd = [[] for i in range(n)]
    ind = [0]*n

    for _ in range(m):
        u,v = LII()
        u -= 1;v -= 1
        d[u].append(v)
        ind[v] += 1
        revd[v].append(u)
    
    ans = []
    L = []
    for i in range(n):
        if ind[i]==0:
            L.append(i)
    for i in L:
        for j in d[i]:
            ind[j] -= 1
            if ind[j]==0:
                L.append(j)

    d = [set(i) for i in d]

    # paths = set([-1])
    paths = [-1]*(n+1)
    paths[-1] = 0
    count = 0
    parent = [-1]*n

    for i in range(1,len(L)):
        prev = -1 if paths[-1]==count else None
        if prev is None:
            for j in revd[L[i]]:
                if paths[j]==count:
                    prev = j
                    break
        if L[i] not in d[L[i-1]]:
            count += 1
        if prev is not None:
            # paths.add(L[i-1])
            paths[L[i-1]] = count
            parent[i] = prev
    
    if count not in paths:
        print("NO")
        return

    state = paths.index(count)
    L2 = [False]*len(L)

    for i in range(len(L)-1,0,-1):
        if state==L[i-1]:
            L2[i] = True
            state = parent[i]

    ans = [[L[0]], []]
    k = 0

    for i in range(1,len(L)):
        if L2[i]:
            ans[(1-k)].append(L[i])
            k ^= 1
        else:
            ans[k].append(L[i])

    if not ans[1]:
        ans[1].append(ans[0].pop())

    print('\n'.join(["YES"]+[str(len(i))+' '+' '.join(map(lambda x:str(x+1),i)) for i in ans]))
solve()
