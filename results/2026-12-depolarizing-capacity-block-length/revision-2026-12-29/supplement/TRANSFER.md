# From a strict quadratic witness to positive unassisted capacity

Let $T=\mathcal N^{\otimes k}$ for a finite-dimensional quantum channel.
For orthonormal inputs $u,v$ write
$\rho=T(uu^*)$ and $C=T(vu^*)$.

**Proposition.** If a complex output matrix $Z$ satisfies
$$
  2|\operatorname{Tr}(ZC)|^2 >
  \operatorname{Tr}\rho(ZZ^*+Z^*Z),                                  \tag{1}
$$
then $Q(\mathcal N)>0$. In a basis diagonalizing $\rho$ with
eigenvalues $p_i$, existence of $Z$ in (1) is equivalent to
$$
  2 R(u,v)>1,\qquad R(u,v)=\sum_{p_i+p_j>0}
                   \frac{|C_{ij}|^2}{p_i+p_j}.                         \tag{2}
$$
The conclusion is existential. A longer finite block admits an input of
positive coherent information. The witness length $k$ need not suffice.

The implication is due to [Goel, §§2–3](https://hexagonmath.org/pdf/2612.01781v1#page=5),
using the reflected signals of [Yu, Lemma 1](https://doi.org/10.5281/zenodo.25136214).
Both sources are recent preprints. We give the argument here in a form using
just two receiver tests. The limiting calculation needs one scalar probability
law and a two-by-two Gram matrix. All entropies below concern finite-dimensional
systems, and no simulation of an entire oscillator decoder is required.

## 1. A finite-dimensional criterion for two pure signals

We use natural logarithms. Consider any channel $S$, a pair of equally
likely unit input vectors $f_+,f_-$, and the label $L\in\{+,-\}$.
The vectors need not be orthogonal. Let $B,E$ be the two outputs of a
Stinespring isometry for $S$, with $B$ the receiver. The average input
has coherent information
$$
 I_c=H(L\mid E)-H(L\mid B).
$$
Indeed, the two output entropies agree on each individual pure input, so
the difference of the two Holevo informations is $I_c$.

For a measurement on $B$ with result $r$, choose any two positive
predicted label probabilities $p_\pm(r)$ summing to one. Data processing
and positivity of classical relative entropy give
$$
 H(L\mid B)\le \mathbb E[-\log p_L(r)] .
$$
In a separate calculation choose a contraction $K$ on $B$ and perform
the two-outcome operation with Kraus operators $K,(I-K^*K)^{1/2}$.
Giving the flag and post-measurement receiver to $E$ can only reduce
the label's conditional entropy. Forgetting both leaves the original
label-environment state. The failure branch has nonnegative conditional
entropy since $L$ is classical. On success the two joint conditional
states are pure. Define
$$
  G_{ij}=\langle f_i,S^*(K^*K)f_j\rangle,\qquad
  F(G)=\frac{\operatorname{Tr}G}{2}
  \left[
    h\left(\frac{G_{++}}{\operatorname{Tr}G}\right)
     -S_{\rm vN}\left(\frac G{\operatorname{Tr}G}\right)
  \right],
$$
where $h$ is binary entropy and $S_{\rm vN}$ is von Neumann entropy.
Then $H(L\mid E)\ge F(G)$. The factor is the success probability and
the normalized Gram matrix gives the nonzero spectrum of the conditional
mixture. Set $F(0)=0$, making $F$ continuous everywhere by boundedness
of both entropies in brackets.

Consequently we only need a strict inequality between $F(G)$ and the
predicted log loss. The two tests are bounds on the same input state.
They entail no communication or side information for the code.

## 2. Phase cancellation and the two limiting tests

For (2), complete positivity gives $C\ker\rho=0$ by applying $T$ to
the two-by-two block matrix of the input pair. Weighted Cauchy–Schwarz
bounds the ratio of $|\operatorname{Tr}ZC|^2$ to the right side of (1)
by $R$, attained for $Z_{ji}=\overline{C_{ij}}/(p_i+p_j)$ on positive
denominators, zero elsewhere, when $C\ne0$. This proves the equivalence.

We may assume $\rho$ invertible. If needed, postprocess $T$ with a
small admixture of maximally mixed replacement. Strictness survives by
continuity, and any positive rate after this operation is achievable
before it. Center $Z$ by subtracting $\operatorname{Tr}(\rho Z)I$.
This preserves its pairing with $C$ and decreases the right side of
(1) by $2|\operatorname{Tr}\rho Z|^2$. Fix its phase so that
$$
 g=\operatorname{Tr} Z C>0,\quad
 a=\operatorname{Tr}\rho ZZ^*,\quad b=\operatorname{Tr}\rho Z^*Z,\quad
 d=a-b .
$$
Stinespring Cauchy–Schwarz gives $g^2\le a$, hence $d>0$ by (1).
Introduce
$$
 \tau=g^2/d,\qquad w=(a+b)/d,\qquad y=w-\tau .
$$
We have $y>0$ since $b>0$, and
$y-(1-\tau)=2b/d$, $y-(\tau-1)=2(a-g^2)/d$.
In particular
$$
                 |1-\tau|\le y<\tau.                                  \tag{3}
$$

For a pair of blocks use $T_2=T\otimes T$ and put
$$
 U=u\otimes u,\qquad V=(v\otimes u+i u\otimes v)/\sqrt2,\qquad
 A=(Z\otimes I-iI\otimes Z)/\sqrt{2d}.
$$
In $\sigma=\rho\otimes\rho$, the means of $A,A^2$ vanish and the
means of $AA^*,A^*A$ are $a/d,b/d$. With $C'=T_2(VU^*)$, the two
pairings $\operatorname{Tr}AC'$, $\operatorname{Tr}AC'^*$ are
$\sqrt\tau,0$, respectively. These identities follow by expanding the
two tensor factors and using the centered mean. Thus $X=A+A^*$,
$Y=(A-A^*)/i$ have ordered second moments $wI+i\Omega$ with
$\Omega_{12}=1=-\Omega_{21}$ and zero diagonal in $\Omega$.

For $M$ pairs let $S_M=T_2^{\otimes M}$, and write
$$
 W_M(z)=\left[e^{i(z_1 X+z_2Y)/\sqrt M}\right]^{\otimes M},
 \qquad
 |\xi;M\rangle=
 \left(\frac{U+\xi V/\sqrt M}{\sqrt{1+|\xi|^2/M}}\right)^{\otimes M}.
$$
Here $z\in\mathbb R^2,\ \xi\in\mathbb C$. For the comparison use on
$L^2(\mathbb R)$ the normalized functions and unitaries
$$
 \phi_\xi(x)=(2\pi)^{-1/4}e^{-x^2/4+\xi x-\xi^2/2-|\xi|^2/2},
 \qquad (W(z)f)(x)=e^{iz_1(x+z_2)}f(x+2z_2).
$$
The span of the $\phi_\xi$ is dense, since even the purely imaginary
parameters test the Fourier transform of a function times a Gaussian.

For $h=1,2$, let $s=\sum_{j=1}^h z_j$. The following matrix-element
limit retains the phases of off-diagonal terms:
$$
 \begin{split}
 \lim_{M\to\infty}
 \langle\eta;M|S_M^*(W_M(z_1)\cdots W_M(z_h))|\xi;M\rangle
  ={}&e^{-y|s|^2/2-i\sum_{j<l}z_j^\mathsf T\Omega z_l}\\
   &{}\times\langle\phi_\eta,W(\sqrt\tau\,s)\phi_\xi\rangle .               \tag{4}
 \end{split}
$$
Indeed, the left side before taking the limit is an $M$-th power. For
fixed parameters, boundedness of $X,Y$ and the identities above give
a one-pair expansion $1+E/M+O(M^{-3/2})$, where
$$
 \begin{split}
 E={}&\bar\eta\xi-\tfrac12(|\eta|^2+|\xi|^2)
   +i\sqrt\tau[(s_1-is_2)\xi+(s_1+is_2)\bar\eta]\\
   &{}-\tfrac w2|s|^2-i\sum_{j<l}z_j^\mathsf T\Omega z_l .
 \end{split}
$$
Integrating the two Gaussians gives $e^E$ for the right side of (4).
At zero argument (4) gives convergence of overlaps. Thus for any fixed
finite linear combinations of the $\phi_\xi$, the corresponding linear
combinations of the $|\xi;M\rangle$ have convergent norms. Normalizing
nonzero combinations and using bilinearity gives (4) with these signals.

**Position test.** For a normalized limiting input $f$, measuring
$\sum_{j=1}^M X_j/\sqrt{M\tau}$ on the receiver gives in the limit
the law of
$$
             r=x+\mathsf N(0,\nu),\qquad x\sim|f(x)|^2 dx,\quad \nu=y/\tau ,
                                                                         \tag{5}
$$
with independent noise. This follows from (4) at $z=(t/\sqrt\tau,0)$
and the continuity theorem for characteristic functions. Bounded continuous
log losses therefore converge.

**Success test.** Fix $s_0>1$ and $D_0=\operatorname{diag}(s_0,1/s_0)$.
Use
$$
 K_M=\frac1{2\pi}\int_{\mathbb R^2}
                  e^{-z^\mathsf T D_0 z/2} W_M(z)\,d^2z .
$$
The positive weight integrates to one, so $K_M$ is a contraction.
It is self-adjoint by the even weight. Applying (4) to its square and
using dominated convergence gives limiting Gram entries
$\langle f_i,H f_j\rangle$, with
$$
 H=\frac1{4\pi}\int_{\mathbb R^2}
         e^{-(z^\mathsf T D_0 z+y|z|^2)/2} W(\sqrt\tau\,z)\,d^2z.
$$
In fact, at fixed sum $z$ the two Weyl arguments can be written
$z/2+r,z/2-r$. Their phase is $e^{-ir^\mathsf T\Omega z}$. Integration
of $e^{-r^\mathsf T D_0 r}$ against this phase gives
$\pi e^{-z^\mathsf T D_0 z/4}$ because
$\Omega^\mathsf T D_0^{-1}\Omega=D_0$. The second factor of
$e^{-z^\mathsf T D_0 z/4}$ comes from the original weights. This
accounts for the factor $1/(4\pi)$, including the contraction scaling.

Both limiting tests are continuous in the normalized signals in $L^2$
for any fixed bounded continuous log losses. Indeed, the position densities
vary continuously in $L^1$ and $H$ is bounded by its integrable weight.
A strict gap for any such signals can therefore be preserved by choosing
finite linear combinations and then sufficiently large finite $M$.

## 3. Reflected signals giving a strict gap

Here is a derivation of the ingredient from Yu in the normalization of
these two tests. Choose
$$
 s_0>\max\{1,y/(\tau^2-y^2)\},\qquad
 \alpha=\frac{1/s_0+y}{4\tau},\quad
 \lambda=\alpha-\frac{\tau}{4(s_0+y)} .
$$
Then $\lambda>0$ since $(s_0+y)(1/s_0+y)>(1+y)^2\ge\tau^2$.
Also $y^2+y/s_0<\tau^2$, so choose $D$ strictly between
$2\alpha$ and $1/(2\nu)$.

Let $f$ be real, smooth and compactly supported in $(0,\infty)$,
extended by zero, with $N_f=\|f\|_2^2>0$. Take
$f_\pm(x)=f(\pm x)/\sqrt{N_f}$. For (5), set
$a_0=D/(1-2\nu D)$ and predict
$$
 p_+(r)=\frac1{1+e^{-a_0 r|r|}},\qquad p_-(r)=p_+(-r).
$$
For $x>0$ and the positive label, the log loss is at most
$e^{-a_0 r^2}+(1+a_0 r^2)\mathbf1_{r<0}$. Gaussian integration bounds
the first expectation by $e^{-Dx^2}$. For the second, on $r<0$
use $(r-x)^2\ge r^2+x^2$, obtaining
$(1+a_0\nu)e^{-x^2/(2\nu)}/2$. By reflection the other label has the
same mean loss. Thus the limiting loss obeys
$$
 N_f\,\mathbb E[-\log p_L(r)]
 \le [1+(1+a_0\nu)/2]\int_0^\infty e^{-Dx^2} f(x)^2\,dx .                  \tag{6}
$$

For the success test, the change of variables $x'=x+2\sqrt\tau\, z_2$
and Gaussian integration in $z_1$ give
$$
 \begin{split}
 H(x,x')&=c\exp\left[-\frac{\tau(x+x')^2}{8(s_0+y)}
                -\frac{(1/s_0+y)(x-x')^2}{8\tau}\right]\\
 &=c\exp[-\alpha(x^2+x'^2)+\lambda(x+x')^2/2],
 \qquad c=\frac1{4\sqrt{2\pi\tau(s_0+y)}} .
 \end{split}
$$
With standard normal measure $\gamma$ define
$$
 (\mathcal A f)(z)=\int_0^\infty f(x)e^{-\alpha x^2+\sqrt\lambda\,zx}\,dx,
 \qquad (Jg)(z)=g(-z).
$$
The Gaussian moment-generating identity expresses $N_f G$ as $c$
times the Gram matrix of $\mathcal A f,J\mathcal A f$ in $L^2(\gamma)$.
Thus if $\mathcal A f\to1$ then $N_f F(G)\to c\log 2$, by homogeneity
and continuity of $F$.

It remains to approach zero on the right of (6) while
$\mathcal A f\to1$. We show density of the pairs
$$
  (e^{-Dx^2/2}f,\mathcal A f)\quad\text{in}\quad
    L^2(0,\infty;\mathbb R)\oplus L^2(\gamma;\mathbb R).
$$
If $(v_0,g_0)$ is orthogonal to them all, the entire function
$$
 L(w)=\int e^{\sqrt\lambda\, zw}g_0(z)\,d\gamma(z)
$$
satisfies $|L(w)|\le\|g_0\|_2e^{\lambda(\Re w)^2}$ by Cauchy–Schwarz.
Entirety follows by Gaussian domination on compact sets. Testing with
compactly supported $f$ shows that, almost everywhere for $x>0$,
$$
 L(x)=-e^{-\delta x^2}v_0(x),\qquad \delta=D/2-\alpha>0.
$$
The average $B(w)=\int_0^1 L(w+t)\,dt$ is entire and satisfies
$|B(x)|\le C e^{-\delta x^2}$ on $x\ge0$ and
$|B(w)|\le C e^{2\lambda(\Re w)^2}$ everywhere, with the same fixed
constant after enlargement.

To show $B=0$, use a sector of angle $0<\beta<\pi/2$ based on the
positive real ray. Define
$$
 b_\beta=\frac{2\lambda\cos^2\beta+\delta\cos(2\beta)}{\sin(2\beta)} .
$$
The function $B(w)e^{(\delta+i b_\beta)w^2}$ is bounded by $C$ on
both rays and grows at most as $C e^{C_\beta |w|^2}$ inside. The same
bound $C$ holds throughout by the maximum principle. Indeed, multiply
first by $e^{-\epsilon(e^{-i\beta/2}w)^\kappa}$ with
$2<\kappa<\pi/\beta$ and the rotated argument in
$[-\beta/2,\beta/2]$. This suppresses the growth uniformly on large
circular arcs. Let the radius tend to infinity and then
$\epsilon\downarrow0$. For fixed $w=re^{i\theta}$, $0<\theta<\pi/2$,
this yields
$$
 |B(w)|\le C e^{r^2(-\delta\cos(2\theta)+b_\beta\sin(2\theta))}
             \qquad(\theta<\beta<\pi/2).
$$
As $\beta\uparrow\pi/2$, $b_\beta\to-\infty$, proving the claim.
Differentiating $B=0$ gives $L(w+1)=L(w)$. Its square integrability
on the positive real ray forces $L=0$ there, hence everywhere. Fourier
uniqueness on the imaginary axis now gives $g_0=0$, and then $v_0=0$.

By density choose pairs tending to $(0,1)$ and fix one with a strict
gap $F(G)>\mathbb E[-\log p_L(r)]$. The common factor $N_f$ has
cancelled. Replace $p_\pm$ by
$(1-\epsilon)p_\pm+\epsilon/2$ for sufficiently small $\epsilon>0$.
This increases losses by at most $-\log(1-\epsilon)$ and makes them
bounded and continuous, as required in Section 2.

## 4. Conclusion

Choose normalized finite linear combinations approximating the two fixed
signals, then take $M$ large enough to preserve the gap for the two
finite tests. Section 1 gives $I_c>0$ on the equal mixture of the
resulting pure inputs to $2kM$ uses of $\mathcal N$. Any initial
receiver postprocessing can be dropped by data processing. The
[quantum coding theorem](https://arxiv.org/abs/quant-ph/0304127)
gives $Q(\mathcal N)\ge I_c/(2kM\log 2)>0$ in bits per use. No lower
bound on this rate uniform in the witness margin is asserted.
