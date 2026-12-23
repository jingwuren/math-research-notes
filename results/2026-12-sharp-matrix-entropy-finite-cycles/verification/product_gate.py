"""Exact moment geometry obstruction and product contraction diagnostics."""
import numpy as np
from pencil_gate import generate,herm
from mpmath import mp
def dev(x,y):
    v=(x-y)/y
    a=v<1.e-4
    tiny=(a & (v>-1.e-4))
    return np.where(tiny,y*v*v*(.5-v/6+v**2/12-v**3/20),x*np.log(x/y)-x+y)
def D(A,B):
    x,X=np.linalg.eigh(herm(A))
    y,Y=np.linalg.eigh(herm(B))
    return (np.abs(X.conj().T@Y)**2*dev(x[:,None],y[None,:])).sum()
def test(n,k,j):
    A,B=generate(n,k,j)
    P,Q=generate(n,k,j+1)
    R=np.stack([A,B,P,Q])
    W=np.kron([[.8,.2],[.2,.8]],[[.7,.3],[.3,.7]])
    O=np.einsum('xy,xij->yij',W,R)
    return sum(D(C,R.mean(0)) for C in O)/sum(D(C,R.mean(0)) for C in R)
if __name__=='__main__':
    for n in [2,3,4,6]:
        for k in [10,1e6]:
            rows=[test(n,k,j) for j in range(20)]
            print(n,k,'ratio max',max(rows))
            assert max(rows)<.36
    mp.dps=160
    h=lambda x:((1+x)*mp.log1p(x)+(1-x)*mp.log1p(-x))/2
    # positive scalar equality limit for a BSC product
    eps=mp.mpf('1e-15')
    print('balanced product tangent gap',mp.nstr(mp.mpf('.36')-h(mp.mpf('.6')*eps)/h(eps),117))
    # Pauli joint moment contradiction, for the unital jointly noncommuting outputs
    print('diagonal projected gap from nearest allowed nonzero sum',mp.nstr(2-mp.sqrt(2),115))
