# Stretched-Exponential Bounds on Quantum Capacity and Block Length for the Qubit Depolarizing Channel

**Long Zhao · Manuscript · December 23, 2026**

The [December 29 research revision](./revision-2026-12-29/) adds a matching assisted lower bound, the endpoint block length window, and bounds at the first zero of the unassisted capacity. [Revised PDF](./revision-2026-12-29/depolarizing_capacity.pdf) · [Finite checks](./revision-2026-12-29/supplement/) · [Separate fixed erasure note](./revision-2026-12-29/erasure/)

## December 23 version

[PDF](./stretched_exponential_depolarizing_capacity.pdf) · [LaTeX source](./stretched_exponential_depolarizing_capacity.tex) · [Bibliography](./stretched_exponential_depolarizing_capacity.bib) · [AI provenance and verification](./ai-provenance/README.md)

Let $\mathcal D_q$ be the qubit depolarizing channel with total Pauli error probability $q=1/4-\Delta$. Theorem 1.1 shows that for every $0<c<C_* = 3\sqrt6\,\pi^2/56$ and all sufficiently small $\Delta>0$,
$$
Q(\mathcal D_q)\le Q_{\mathrm{ss}}(\mathcal D_q)
\le \exp\!\left(-\frac{c}{\sqrt\Delta}\right).
$$
Here $Q_{\mathrm{ss}}$ is the capacity assisted by a symmetric side channel.

Theorem 1.2 considers the unassisted channel. For $n\le\exp(c/\sqrt\Delta)$, its environment distinguishes any pair of $n$-qubit inputs at least as well as the receiver in Umegaki relative entropy. The inputs may be entangled across the $n$ uses. In this range the optimized coherent and private information are both zero.

The capacity argument uses the single-letter expression for symmetric-side assistance and quantitative comparison tests for the complementary channel. [Smith, Smolin and Winter](https://arxiv.org/abs/quant-ph/0607039) · [Iyer et al.](https://arxiv.org/abs/2612.21041)

Build with `latexmk -pdf stretched_exponential_depolarizing_capacity.tex`. The [section files](./sections/) are part of the source.

The [output-majorization manuscript](../2026-12-qubit-depolarizing-output-majorization/) studies the ordered output spectra for the same qubit channel family. Its depolarizing parameter is $p=4q/3$ in terms of the total Pauli error probability $q$ used here.

## Citation

Long Zhao. *Stretched-Exponential Bounds on Quantum Capacity and Block Length for the Qubit Depolarizing Channel*. Manuscript, December 23, 2026. [Versioned PDF](https://github.com/jingwuren/math-research-notes/blob/c79631cd1003f8215a3da80aee2ed61a4bdcaa42/results/2026-12-depolarizing-capacity-block-length/stretched_exponential_depolarizing_capacity.pdf)
