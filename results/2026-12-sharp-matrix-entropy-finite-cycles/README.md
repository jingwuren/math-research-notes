# Sharp complete modified logarithmic Sobolev inequalities on finite cycles

**Research note, December 12, 2026. Curated by Long Zhao.**

[PDF](./sharp_matrix_entropy_finite_cycles.pdf) · [LaTeX source](./sharp_matrix_entropy_finite_cycles.tex) · [AI provenance and checks](./ai-provenance/README.md)

Let $C_n$ be the uniform cycle with $n\ge4$. Each site jumps to each of its two neighbors at rate one. For positive matrix fields $G$, set $M=\mathbb E G$ and
$$
H(G)=\mathbb E\operatorname{Tr}(G_i\log G_i)-\operatorname{Tr}(M\log M).
$$
The note proves $I_L(G)\ge 2\lambda_1 H(G)$, where $I_L$ is the entropy production and $\lambda_1=4\sin^2(\pi/n)$. Thus the scalar and complete modified logarithmic Sobolev constants both equal $\lambda_1$. A first Fourier mode gives sharpness, and a positive remainder gives strictness for nonconstant fields.

The proof expands a shifted square on oriented edges. A cubic trace identity uses the two incident edges at each vertex. An auxiliary flow and integration over common resolvent shifts then carry the estimate to the entropy relative to the arithmetic mean. The argument also treats normal positive functionals on von Neumann algebras. On the $d$-cube with each bit flipping at rate one, the note obtains the optimal remainder
$$
I_L(G)-4H(G)\ge \frac{4}{3d}\frac{H(G)^2}{m},
$$
where $m>0$ is the mass of the mean.

Frank and Ivanisvili computed the scalar log-Sobolev constant for squared functions on the same cycles. This note treats continuous-time entropy production for positive fields, with an arbitrary reference algebra. [Frank and Ivanisvili, *The sharp log Sobolev inequality on finite cycles*](https://arxiv.org/abs/2605.29035)

Build with `latexmk -pdf sharp_matrix_entropy_finite_cycles.tex`. The [verification scripts](./verification/) require NumPy, SciPy and mpmath. Run `python verification/shared_cycle.py` to replay the finite checks.

## Citation

Long Zhao (curator). *Sharp Complete Modified Logarithmic Sobolev Inequalities on Finite Cycles*. Proof note, December 12, 2026. [Versioned PDF](https://github.com/jingwuren/math-research-notes/blob/c79631cd1003f8215a3da80aee2ed61a4bdcaa42/results/2026-12-sharp-matrix-entropy-finite-cycles/sharp_matrix_entropy_finite_cycles.pdf)
