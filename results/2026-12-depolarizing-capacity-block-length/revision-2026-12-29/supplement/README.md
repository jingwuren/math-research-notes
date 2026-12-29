# Reproducible calculations

Run from this directory in Python 3 with assertions enabled. The calculations here used SymPy 1.14.0 and mpmath 1.3.0. Each script has a corresponding output file from the replay. The separate erasure paper has [two more checks](../erasure/README.md).

~~~text
python -m pip install -r requirements.txt
python -B constants_exact.py
python -B spin_chain_exact.py
python -B verify_entropy_integral.py
python -B verify_alpha_cutoff.py
python -B threshold_exact.py
~~~

| Script and output | Scope |
|---|---|
| [Constants](constants_exact.py) · [output](constants_exact.out.txt) | Symbolic derivatives of the local lift, the two rectangle expansions and the four equivalent expressions for the exponent. |
| [Spin chain](spin_chain_exact.py) · [output](spin_chain_exact.out.txt) | Exact Pauli and transfer identities. At lengths one and two the averaged squared insertion divided by $a_L$ is $5/14$ and $12/49$, respectively. The estimate for all lengths is proved in Lemma 3.2. |
| [Entropy integral](verify_entropy_integral.py) · [output](verify_entropy_integral.out.txt) | One-node algebra and a high-precision comparison of the two integrated contributions in Lemma 3.3. The common second-order contribution cancels after the trace and integral. |
| [Gaussian cutoff](verify_alpha_cutoff.py) · [output](verify_alpha_cutoff.out.txt) | Symbolic coefficients and selected numerical quadratures and meshes. The uniform bounds and passage to the limit are analytic. |
| [Pauli certificate](threshold_exact.py) · [data](full_witness.json) · [output](threshold_exact.out.txt) | Exact three-use arithmetic over all 64 words, plus symbolic verification of the sitewise Pauli expansion and triple inverse in Section 6. |

## Interpreting the certificate

Write $T=\mathcal D_q^{\otimes3}$ at the exact rational number

$$
q=\frac{22139222157712458061741315580171}{10^{32}}.
$$

The file stores an unnormalized vector $u$ and a real matrix $H$ under keys **u** and **x**. Put $z=T(H)u$, $L=2z^\dagger z$ and $R=u^\dagger T(HH^\dagger+H^\dagger H)u$. The script proves $u^\dagger z=0$, $R>0$ and $10^{32}(L-R)>3R$ by exact arithmetic.

To match [the transfer argument](TRANSFER.md), take the two unit signals $u/\|u\|$ and $z/\|z\|$ and the test $Z=H^\dagger$. Self-adjointness of the Pauli channel makes the two sides of its first inequality equal to $L/\|u\|^2$ and $R/\|u\|^2$. The cited [Goel criterion](https://hexagonmath.org/pdf/2612.01781v1) then gives positivity at some finite length, potentially much larger than three. Strictness would put the first zero above this value of $q$. See also [Aharodni's finite-test analysis](https://chotaai.com/en/research/depolarizing-threshold/). The principal results do not rely on this inference.
