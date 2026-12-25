# Output Majorization for Tensor Powers of Qubit Depolarizing Channels

**Unverified research manuscript · December 25, 2026**

[PDF](./qubit_depolarizing_output_majorization.pdf) · [LaTeX source](./qubit_depolarizing_output_majorization.tex) · [Bibliography](./qubit_depolarizing_output_majorization.bib) · [AI provenance and verification](./ai-provenance/README.md)

The manuscript asks whether a pure product input majorizes every output of $\Omega_p^{\otimes n}$, where
$$
\Omega_p(X)=(1-p)X+\frac p2\operatorname{Tr}(X)I_2,\qquad 0\le p\le \frac43 .
$$
Its comparison concerns the partial sums of the ordered output eigenvalues, also known as Ky Fan sums.

- **Four qubits.** The draft gives an argument for arbitrary input states and the full physical range of $p$. It also treats nonnegative linear combinations of the embedded marginal layers.
- **Structured inputs at arbitrary block length.** The draft treats convex combinations of local-unitary images of pure stabilizer states and, separately, of states supported on the symmetric subspace.
- **Local comparison.** At $p=1/2$, the draft bounds Ky Fan sums through any prescribed Hamming-weight shell near a pure product state. The bound has a quadratic deficit and the neighborhood radius depends on the shell, uniformly in the number of qubits.

The general comparison for unrestricted inputs on five or more qubits remains open in the manuscript. The proofs are awaiting human mathematical verification.

Build with `latexmk -pdf qubit_depolarizing_output_majorization.tex`. The [section files](./sections/) are part of the source.

## Citation

*Output Majorization for Tensor Powers of Qubit Depolarizing Channels*. Unverified research manuscript, December 25, 2026. [Versioned PDF](https://github.com/jingwuren/math-research-notes/blob/1e5a59eb5edeb1586a399b5a7fa2371726a4256f/results/2026-12-qubit-depolarizing-output-majorization/qubit_depolarizing_output_majorization.pdf)
