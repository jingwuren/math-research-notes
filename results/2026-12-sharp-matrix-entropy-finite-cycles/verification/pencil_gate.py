"""Numerical attempts at testing-law domination, including a bent logarithm."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.linalg import eigvalsh
from numpy.linalg import eigh
rng=np.random.default_rng(64032)
def herm(A):return (A+A.conj().T)/2
def spectral(A,f):
    d,U=eigh(herm(A))
    return (U*f(d))@U.conj().T
def log(A):return spectral(A,np.log)
def trace_exp(H):return np.exp(np.linalg.eigvalsh(herm(H))).sum()
def generate(n,k,j):
    A=np.diag(np.geomspace(1,k,n))
    z=rng.normal(size=A.shape)+1j*rng.normal(size=A.shape)
    if j%5==0:
        v=np.arange(n)
        z=1j/(np.eye(n)+v[:,None]-v[None,:])-1j*np.eye(n)
    unit=np.linalg.qr(z)[0]
    B=(unit*np.exp(rng.uniform(0,np.log(k),n)))@unit.conj().T
    return A,herm(B)*np.trace(A)/np.trace(B).real
def evaluate(A,B):
    # scalar law on log ratio u has survival Tr A 1_(B-exp(u)A)>0
    knots=np.log(eigvalsh(B,A))
    lo,hi=knots.min(),knots.max()
    x,w=np.polynomial.legendre.leggauss(42)
    edges=np.unique(np.r_[knots,np.linspace(lo,hi,2+int(hi-lo))])
    u=(edges[:-1,None]+np.diff(edges)[:,None]*(1+x)*.5).ravel()
    w=(np.diff(edges)[:,None]*.5*w).ravel()
    d,V=eigh(B-np.exp(u)[:,None,None]*A)
    surv=((d>0)*np.einsum('kij,kij->kj',V.conj(),A@V).real).sum(1)
    LA,LB=log(A),log(B)
    def ratio(c,b,p):
        M=(1-p)*A+p*B
        g=lambda u:c*u-b*np.log(1-p+p*np.exp(u))
        right=np.exp(g(lo))*np.trace(A)+np.dot(w*surv,np.exp(g(u))*(c-b*p*np.exp(u)/(1-p+p*np.exp(u))))
        return trace_exp(LA+c*(LB-LA)-b*(log(M)-LA))/right
    return [ratio(*t) for t in [(3,0,.5),(1.3,0,.5),(.6,0,.5),(1.2,.8,.4),(.5,.8,.5),(.5,1.8,.3)]]
if __name__=="__main__":
 for n in [2,3,4,6]:
    for k in [5,100,1e5,1e9]:
        q=np.array([evaluate(*generate(n,k,j)) for j in range(25)])
        print(n,k,'max',q.max(0),'min',q.min(0),flush=True)
