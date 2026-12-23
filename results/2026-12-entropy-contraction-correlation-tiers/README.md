# Entropy Contraction Across Correlation Tiers

**Research draft, December 4, 2026**

[PDF](./entropy_contraction_correlation_tiers.pdf) · [LaTeX source](./entropy_contraction_correlation_tiers.tex) · [Bibliography](./entropy_contraction_correlation_tiers.bib) · [AI provenance and checks](./ai-provenance/README.md)

How does the correlation between a system and a passive reference affect its entropy contraction coefficient? Fix a channel compatible with a conditional expectation $\mathcal E$. The reference state in the fixed-reference ratio is the image of the input under $\mathcal E$ on the system and the identity on the reference. The coefficient $\eta_{\alpha,\mathrm{PPT}}$ optimizes this ratio over joint states that are positive under partial transposition. The separable coefficient uses separable states, and the complete coefficient allows all bipartite inputs. A larger $\eta$ means slower contraction.

The manuscript computes the PPT Pimsner–Popa index for a faithful conditional expectation. The tracial partial reset on $M_2\otimes M_3$ has indices $(K_{\rm sep},K_{\rm PPT},K_{\rm cb})=(6,9,9)$. The index gives a bound on the ratio of operators. The exact entropy coefficients can also depend on the divergence order.

For a fixed channel $T_p=p\,\mathrm{id}+(1-p)(\operatorname{Tr}_B\otimes\tau_5)$ on $M_2\otimes M_5$ with $p=1/20$, the manuscript obtains the following fixed-reference comparisons. Orders greater than one apply to both the sandwiched and Hirche–Tomamichel divergences.

| Order $\alpha$ | Comparison |
| :--- | :--- |
| $1$ (Umegaki) | $\eta_{\alpha,\rm sep}<\eta_{\alpha,\rm PPT}=\eta_{\alpha,c}$ |
| $11/10$ | $\eta_{\alpha,\rm sep}<\eta_{\alpha,\rm PPT}$ |
| $2$ | $\eta_{\alpha,1}=\eta_{\alpha,\rm sep}=\eta_{\alpha,\rm PPT}<\eta_{\alpha,c}$ |
| $16$ | $\eta_{\alpha,\rm sep}<\eta_{\alpha,\rm PPT}<\eta_{\alpha,c}$ |

The manuscript also treats classical kernels with quantum reference systems and a separate optimization over invariant reference states. For definitions and background on integral Rényi divergences and index-based reset estimates, see the following sources. [Hirche and Tomamichel](https://arxiv.org/abs/2306.12343) · [Gao and Zhao](https://arxiv.org/abs/2608.19685)

Build with `latexmk -pdf entropy_contraction_correlation_tiers.tex`. The [figures](./figures/) accompany the source. The [verification folder](./verification/) checks selected PPT indices and separation examples.

## Citation

*Entropy Contraction Across Correlation Tiers: Matrix-Cone Geometry, Bound Entanglement, and Reference Optimization*. Research draft, December 4, 2026. [Versioned PDF](https://github.com/jingwuren/math-research-notes/blob/c79631cd1003f8215a3da80aee2ed61a4bdcaa42/results/2026-12-entropy-contraction-correlation-tiers/entropy_contraction_correlation_tiers.pdf)
