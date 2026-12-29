# Sharp Assisted Capacity Asymptotics and a Block Length Converse for the Qubit Depolarizing Channel

**Long Zhao · Revision of December 29, 2026 · Research manuscript awaiting author review**

[Single-column PDF](depolarizing_capacity.pdf) · [Two-column PDF](depolarizing_capacity_two_column.pdf) · [Source](depolarizing_capacity.tex) · [References](references.bib) · [Verification](supplement/README.md) · [AI assistance](ai-provenance/README.md)

## What changed

The [December 23 manuscript](https://github.com/jingwuren/math-research-notes/blob/c79631cd1003f8215a3da80aee2ed61a4bdcaa42/results/2026-12-depolarizing-capacity-block-length/stretched_exponential_depolarizing_capacity.pdf) gave an assisted upper bound and an unassisted block length converse with each fixed exponent below $C_*=3\sqrt6\,\pi^2/56$. The revision adds a matching assisted construction, retains the endpoint exponent in the unassisted comparison, and studies the first zero of the ordinary capacity separately. The numerical supplement is independent of the asymptotic proofs.

## Research questions and results

Write $q=1/4-\Delta$ for the total Pauli error probability and $t=1-4q/3$ for the retention.

**How quickly does the assisted capacity vanish?** [Iyer et al.](https://arxiv.org/abs/2612.21041) determined the order of the arm dimension required for one-use positivity. [Richards-Smith, Theorem 1.2](https://doi.org/10.5281/zenodo.25368801) bounded the lower and upper limits of $\sqrt\Delta\ln(1/Q_{\rm ss})$ between $C_*$ and $C_*\sqrt{1.0012323}$. [Yan and Gan, Theorem 11.1](https://hexagonmath.org/abs/2612.06437v1) also obtained two-sided stretched-exponential bounds. Theorem 1.1 closes the gap between the constants.

$$
\lim_{\Delta\downarrow0}\sqrt\Delta\ln\frac1{Q_{\rm ss}(\mathcal D_{1/4-\Delta})}=C_* .
$$

At each fixed accuracy $\varepsilon>0$, an arm dimension $d\ge K_\varepsilon/\sqrt\Delta$ suffices to achieve at least $\exp[-(C_*+\varepsilon)/\sqrt\Delta]$ for small $\Delta$. The proof combines a spin chain with a finite binary ensemble.

**When can an unassisted block detect positivity?** [Yan and Gan, Theorem 9.1](https://hexagonmath.org/api/v1/works/2612.06437v1/source?path=blocks.tex) obtained the exponential obstruction with an unspecified positive constant. Theorem 1.2 compares every pair of inputs for

$$
n\le b\Delta\exp(C_*/\sqrt\Delta).
$$

The environment dominates the receiver in relative entropy. Both optimized coherent and private information vanish. Corollary 1.4 quantifies the gap. The pair can be entangled across all uses. A common noiseless reference changes the comparison.

**What if the ordinary capacity first vanishes below the cloning boundary?** Let $q_c$ be that first zero and $n_+(q)$ the first block with positive coherent information. [Bhalerao et al., Theorem 3](https://arxiv.org/abs/2612.22841v1) exclude a fixed finite truncation. [Yan and Gan, Theorems 6.3 and 6.4](https://hexagonmath.org/api/v1/works/2612.06437v1/source?path=response.tex) obtain a logarithmic bound for arbitrary inputs at an interior threshold and a reciprocal bound for a restricted class. Theorem 6.1 gives $n_+(q_c-\delta)=\Omega(1/\delta)$ for arbitrary inputs. Theorem 6.2 identifies the exponential base of the normalized deficit as $\sqrt{1-(1-4q_c/3)^2}$.

## Open questions

Does the ordinary capacity stay positive up to $1/4$? If it does, can unassisted witnesses attain the exponent in the lower bound on their length? What is the next term in the logarithm of the assisted capacity, and how does the dimension cost depend on exponent accuracy?

## Related material

- The [three-page proof extract](Depolarizing_Information_Loss.pdf) and [source](Depolarizing_Information_Loss.tex) isolate the information loss argument conditional on a spectral estimate. The main paper proves that estimate in Lemma 5.2. Both versions use [the same proof of contraction](sections/contraction.tex).
- [Fixed erasure assistance](erasure/README.md) is a separate manuscript. It distinguishes four-dimensional and qubit erasure inputs and records where the assisted exponent enters.
- The [finite checks](supplement/README.md) include the rational Pauli witness, spin-chain algebra and filter tests. A three-use quadratic test does not determine the first positive coherent information length.

## Building

Run these commands from this directory with IEEEtran, pdfLaTeX, BibTeX and latexmk installed. The erasure paper has its own [build instructions](erasure/README.md).

~~~text
latexmk -pdf -halt-on-error depolarizing_capacity.tex
latexmk -pdf -halt-on-error depolarizing_capacity_two_column.tex
latexmk -pdf -halt-on-error Depolarizing_Information_Loss.tex
~~~

## Citation

Long Zhao. *Sharp Assisted Capacity Asymptotics and a Block Length Converse for the Qubit Depolarizing Channel*. Research manuscript, December 29, 2026. [Versioned PDF](https://github.com/jingwuren/math-research-notes/blob/ba72ecb316698fd37358013bf7d215b8cd4c1619/results/2026-12-depolarizing-capacity-block-length/revision-2026-12-29/depolarizing_capacity.pdf).
