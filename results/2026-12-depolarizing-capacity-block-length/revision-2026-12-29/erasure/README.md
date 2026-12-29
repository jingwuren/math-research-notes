# Fixed Erasure Assistance and the First Positive Block Length

[Single-column manuscript](fixed_erasure.pdf) · [Two-column manuscript](fixed_erasure_two_column.pdf) · [Source](fixed_erasure.tex)

Theorem 1.1 treats independent erasures of an input of dimension four or two with probability one half. Both products detect positivity of symmetric-side-channel-assisted capacity. For bounded channel dimensions, the first positive coherent and private information lengths for dimension four, and the first positive private information length for dimension two, have order $1+\ln d_+$. Here $d_+$ is the least sufficient symmetric output arm dimension. The qubit erasure simulation for coherent information proves positivity and gives no logarithmic upper bound.

Corollary 1.2 applies the conversion to the qubit depolarizing channel. The threshold and logarithmic block lengths use [Iyer et al.](https://arxiv.org/abs/2612.21041v1). The exact rate exponent for the four-dimensional erasure product additionally uses the assisted upper bound and the actual binary ensemble constructed in [Section 3 of the companion manuscript](../depolarizing_capacity.pdf). The argument does not determine the threshold of the unassisted channel.

The source note carried no byline. The present draft preserves that status. Its references are embedded in the source.

## Citation

*Fixed Erasure Assistance and the First Positive Block Length*. Research note, December 29, 2026. [Versioned PDF](https://github.com/jingwuren/math-research-notes/blob/ba72ecb316698fd37358013bf7d215b8cd4c1619/results/2026-12-depolarizing-capacity-block-length/revision-2026-12-29/erasure/fixed_erasure.pdf).

## Rebuilding

Run both commands twice from this directory with IEEEtran and pdfLaTeX installed.

```text
pdflatex -interaction=nonstopmode -halt-on-error fixed_erasure.tex
pdflatex -interaction=nonstopmode -halt-on-error fixed_erasure_two_column.tex
```

## Finite checks

These scripts require Python 3, NumPy and SymPy. Run them with assertions enabled.

```text
python -B checks/verify_erasure_coding.py
python -B checks/verify_qubit_helper.py
```

The checks were replayed with Python 3.14.6, NumPy 2.5.1 and SymPy 1.14.0.

| Calculation | Replayed result in bits |
| --- | ---: |
| Four independent erasures, prior $1/2$, observed coherent information $G/16$ | 0.013652830815 |
| Four independent erasures, prior $1/101$, observed coherent information $G/16$ | 0.001140511947 |
| Three qubit erasures, average private information | 0.000010294520 |
| Lower bound from the quadratic penalty in the same example | 0.000007190404 |

The first script checks every one of the sixteen flags for each prior. It uses exact integer Gram matrices and characteristic polynomials, then evaluates entropy numerically. The second script checks the four Pauli intertwining identities and twelve partial traces exactly and tests the eight retention patterns numerically. These finite examples exercise the constructions in Sections 3 and 4. They do not certify the general proofs or the limiting exponent.
