"""Checks of the supplied cycle argument. All rates per neighbor are one."""
import numpy as np
from mpmath import mp
from pencil_gate import generate, spectral, herm
from product_gate import D

def parameters(n,lam,a):
    if n==4:return 3,1/48
    return 2,lam**2/4*(1-lam*(n+8.5)/(36*a))

def run(n,d,j):
    # Noncommuting inputs with noncentral actual mean, including Hilbert seeds.
    a=np.stack([generate(d,1e6 if j%2 else 20,7*j+s)[1]*(1+.1*(s%3))
                for s in range(n)])
    m=a.mean(0)
    h=sum(D(x,m) for x in a)
    prod=sum(D(a[i],a[i-1])+D(a[i-1],a[i]) for i in range(n))
    inv=spectral(m,lambda x:x**(-.5))
    A=np.stack([herm(inv@x@inv) for x in a])
    X=A-np.eye(d)
    T=(X@X).mean(0)
    U=np.fft.fft(X,axis=0)/n
    l=4*np.sin(np.pi*np.arange(n)/n)**2
    lam=l[1]
    z=np.linalg.norm(U[2:-1])
    bound=6*np.sqrt((1-lam/l[2])/lam)*z*np.linalg.norm(T)
    cubic=np.trace((X@X@X).mean(0)).real
    l[0]=1
    Y=np.fft.ifft(n*U/l[:,None,None],axis=0)
    J=0
    bracket=0
    for i in range(n):
        for k in ((i+1)%n,(i-1)%n):
            diff=A[i]-A[k]
            W=Y[i]-Y[k]-T/2
            J+=np.trace(np.linalg.solve(A[i],diff@diff)).real/(2*n)
            bracket+=np.trace(A[i]@W@W).real/(2*n)
    error=bracket-(np.trace((X@Y).mean(0)).real+cubic/6-np.trace(T@T).real/4)
    t,c=parameters(n,lam,1-lam/l[2])
    assert c>0
    q1=(J-lam*np.trace(T).real)/(c*np.trace(np.linalg.matrix_power(T,t)).real)
    q2=(prod-2*lam*h)/(n*c/((2*t-1)*t*n**t)*(h/n)**t/(np.trace(m).real**(t-1)))
    return prod/(2*lam*h), J/(lam*np.trace(T).real), abs(cubic)/bound,abs(error)/(1+abs(bracket)),q1,q2

def mp_case(n,near):
    mp.dps=240
    tr=lambda A:A[0,0]+A[1,1]
    lam=4*mp.sin(mp.pi/n)**2
    c=lambda i:mp.cos(2*mp.pi*i/n)
    s=lambda i:mp.sin(2*mp.pi*i/n)
    def raw(i):
        if near:
            u=mp.mpf('1e-28')
            return mp.eye(2)+u*mp.matrix([[c(i),s(i)/2],[s(i)/2,-c(i)]])+u**2*c(2*i)*mp.diag([1,2])
        R=mp.matrix([[c(i),-s(i)],[s(i),c(i)]])
        return R*mp.diag([1,mp.mpf('1e-60')])*R.T*(1+mp.mpf(i)/n)
    def average(a):return sum(a,mp.zeros(2))/n
    def D_e(a,b):
        x,U=mp.eigsy(a)
        y,V=mp.eigsy(b)
        C=U.T*V
        return mp.fsum(C[i,j]**2*(x[i]*mp.log(x[i]/y[j])-x[i]+y[j])
                       for i in range(2) for j in range(2))
    a=[raw(i) for i in range(n)]
    M=average(a)
    e,U=mp.eigsy(M)
    B=U*mp.diag([1/mp.sqrt(t) for t in e])*U.T
    A=[B*x*B for x in a]
    h=sum(D_e(x,M) for x in a)/n
    ratio=sum(D_e(a[i],a[i-1])+D_e(a[i-1],a[i]) for i in range(n))/(2*lam*n*h)
    T=average([(x-mp.eye(2))**2 for x in A])
    J=mp.fsum(tr(A[i]**-1*(A[i]-A[(i+t)%n])**2) for i in range(n) for t in (1,-1))/(2*n)
    assert ratio>1 and J>lam*tr(T)
    t,c=(3,mp.mpf(1)/48) if n==4 else parameters(n,lam,1-lam/(4*mp.sin(2*mp.pi/n)**2))
    q1=(J-lam*tr(T))/(c*tr(T**t))
    q2=((ratio-1)*2*lam*h)/(c/((2*t-1)*t*n**t)*h**t/tr(M)**(t-1))
    assert min(q1,q2)>1
    if n==4:
        opt=(ratio-1)*2*lam*tr(M)/h
        assert opt>mp.mpf(2)/3
        print('mp observed C4 quadratic ratio',mp.nstr(opt,65))
    print('mp factors over proposed remainders',mp.nstr(q1,32),mp.nstr(q2,32))
    print('mp',n,'near' if near else 'ill-conditioned','I/(2 lambda H)-1',mp.nstr(ratio-1,114))
    print('mp normalized J/(lambda tr T)-1',mp.nstr(J/(lam*tr(T))-1,114))

def cubes():
    mp.dps=240
    u=mp.mpf('1e-28')
    ht=((1+u)*mp.log1p(u)+(1-u)*mp.log1p(-u))/2
    b=(2*u*mp.atanh(u)-4*ht)/ht**2
    assert b>mp.mpf(4)/3
    print('mp scalar bit optimality limit error',mp.nstr(b-mp.mpf(4)/3,115))
    for d in (1,2,3,5):
        ratios=[]
        for dim in (2,3,4,6):
            for j in range(8):
                a=np.stack([generate(dim,10**(2+4*(j%2)),i+11*j)[1]*(1+.2*(i%3)) for i in range(2**d)])
                m=a.mean(0)
                h=sum(D(x,m) for x in a)/len(a)
                prod=sum(D(x,a[i^(1<<k)]) for i,x in enumerate(a) for k in range(d))/len(a)
                ratios.append((prod-4*h)*np.trace(m).real/h**2)
        print('cube',d,'samples',len(ratios),'min ratio',min(ratios),'target',4/(3*d))
        assert min(ratios)>4/(3*d)

if __name__=='__main__':
    for n in (4,5,6,7,8,11,27,64):
        vals=np.array([run(n,d,j) for d in (2,3,4,6) for j in range(12)])
        result=(*vals[:,:2].min(0),*vals[:,2:4].max(0))
        print(n,'samples',len(vals),'min ratios, max cubic fraction, max bracket error',*(float(x) for x in result))
        assert min(result[:2])>1 and result[2]<1 and result[3]<1e-9
        print('min factors over proposed remainders',*map(float,vals[:,4:].min(0)))
        assert vals[:,4:].min()>1
    for n in (4,5,6):
        for near in (False,True):mp_case(n,near)
    cubes()
