"""Exact algebra for the unassisted threshold note. Run without python -O."""
import itertools
import json
from pathlib import Path
import sympy as s

if not __debug__:
    raise RuntimeError("Enable assertions")
I = s.eye(2)
P = [s.Matrix([[0, 1], [1, 0]]), s.Matrix([[0, -s.I], [s.I, 0]]), s.diag(1,-1)]
t = s.symbols('t', positive=True)

def dep(x, w):
    return w*x+(1-w)*s.trace(x)*I/2

d = (1-t)**2/(4*t)
e = (1+t)**2/(4*t)
f = (1-t**2)/(4*t)
for i in range(3):
    j,k=(i+1)%3,(i+2)%3
    for a in [I]+P:
        y=dep(dep(a,1/t)*P[i],t)
        expected=d*P[i]*a+e*a*P[i]+s.I*f*(P[j]*a*P[k]-P[k]*a*P[j])
        assert (y-expected).applyfunc(s.cancel)==s.zeros(2)

def tup(v):
    return [s.I*(v[(i+1)%3]*P[(i+2)%3]-v[(i+2)%3]*P[(i+1)%3]) for i in range(3)]

def list_to_matrix(v):
    return s.Matrix.vstack(*[z.T for z in v])

T = s.Matrix.hstack(*[list_to_matrix(tup([s.eye(6)[k,2*j:2*j+2] for j in range(3)])) for k in range(6)])
assert T*T+T==2*s.eye(6)
assert (s.eye(6)*d+f*T).det().factor()==s.factor((d+f)**4*(d-2*f)**2)
print("Verified the Pauli expansion and the inverse on all triples of rows.")

data=json.loads(Path(__file__).with_name('full_witness.json').read_text())
q=s.Rational(data['q'])
assert q==s.Rational('0.22139222157712458061741315580171')
u,H=s.Matrix(data['u']),s.Matrix(data['x'])
p=[1-q,q/3,q/3,q/3]
operators=[I]+P

def dep3(x):
    out=s.zeros(8)
    for lab in itertools.product(range(4),repeat=3):
        op=s.kronecker_product(*(operators[i] for i in lab))
        out+=s.prod(p[i] for i in lab)*op*x*op.H
    return out

z=dep3(H)*u
assert (u.H*z)[0]==0
lhs=2*(z.H*z)[0]
rhs=(u.H*dep3(H*H.H+H.H*H)*u)[0]
assert lhs>rhs>0 and (lhs-rhs)*10**32>3*rhs
print("Replayed all 64 terms of the rational Pauli certificate.")
print("Total error",q)
print("Relative violation >", s.Rational(3,10**32))
print("Exact relative violation",(lhs-rhs)/rhs)
