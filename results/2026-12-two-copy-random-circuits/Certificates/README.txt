Version 1.0 of the local certificate package

Checked with CPython 3.14.6 and NumPy 2.5.1. The five verification files
are pinned by byte-exact digests in SHA256SUMS.txt. Run the following
in this directory before verification to check the file versions.

    python -c "import hashlib,pathlib; p=pathlib.Path; assert all(hashlib.sha256(p(f).read_bytes()).hexdigest()==v for v,f in (line.split() for line in p('SHA256SUMS.txt').read_text().splitlines()))"

For redistribution in a GitHub release, preserve these bytes (including
line endings), include the scripts, witness file, README and digest list,
and tag the same snapshot as v1.0. The local files suffice to reproduce
the checks without a remote repository.

Exact checks for the two-copy circuit paper

Run the following from this directory with Python 3.10 or later and NumPy.
Keep assertions enabled (omit -O and -OO and leave PYTHONOPTIMIZE unset).
No solver, network access or search step is needed.

    python verify_path_entropy.py
    python verify_qudit_path.py
    python verify_path_production.py
    python verify_qudit_production.py

The first two commands check one observation in the discrete scan for
qubits and higher dimensions, respectively. They check 124 and 4,480
matrices. The last two commands check the continuous production
inequalities, with 172 and 2,332 matrices, respectively. The last
command also checks 1,440 scalar coefficients. A failed assertion or
exception signals a failed check.

Keep all five verification files together. The first script reads the rational data
in path_entropy_witnesses.json. The scripts share auxiliary routines and
embed the remaining witness data. These default checks verify fixed
certificates by exact arithmetic. Optional witness search modes are
unrelated to verification and may require additional packages.

Correspondence with the manuscript

The four commands follow the order of the rows in the opening table
of Appendix A. The subsection labels identify each test.

A.1   Discrete entropy, q = 2, verify_path_entropy.py
      The sign field f = +/-2^(-j) is encoded as the integer +/-j in
      path_entropy_witnesses.json. The worked case f = 1/2 in the paper
      therefore uses field code +1. The saved_certificates routine
      decodes the data, and matrices constructs four rational matrices.
      Taking a scalar Schur complement at each successive leading
      pivot gives ten pivots per matrix, all greater than 1/500.

A.2   Discrete entropy, q >= 3, verify_qudit_path.py
      The example attaining polynomial degree 80 corresponds to the
      entry end_blocks(r)[0,0,4,4] in zero-based indexing. It uses
      f = r and the first sign-pair vertex. To form R(r), multiply that
      entry by (1+r^2)^10 (1-r^2)^8. It has R(0) = 1/8. The differences
      routine forms P(q) = q^80 R(1/q) starting at q = 8. For this entry,
      Delta^80 P(8) / 80! = 1/8 and Delta^81 P(8) = 0.

A.3   Entropy production, q = 2, verify_path_production.py
      The checks cover the 30 signed fields with j from 1 through 15
      and the two intervals adjoining zero.

A.4   Entropy production, q >= 3, verify_qudit_production.py
      In the mathematical basis, numbered from one, the null direction
      at u = 0 is e_1. At order 40 the null directions are e_2, e_10,
      e_15, e_3 + e_12 + e_14, e_16, e_18 and e_19. The corresponding
      array indices are one less than the displayed subscripts.

A.5 is a separate scalar comparison. It is independent of these four
programs and is excluded from their verification counts.
