#!/usr/bin/env python3
# =============================================================================
# Spectral Device 1.0 | Extension II: Spectral Recovery
# Information Reconstruction Through Violation-Energy Relaxation
#
# Robert W. Jones
# CornfieldLabs LLC
# November 2026
#
# Original: Foundations of the Spectral Computer (October 2025)
# DOI: 10.17605/OSF.IO/4VPUF
#
# Repository: ZeroPhi
# Parent implementation: spectral_device.py
# Computational extension: spectral_sat.py
# Recovery extension: spectral_recovery.py
#
# Copyright 2026 Robert W. Jones and CornfieldLabs LLC.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright 2026 Robert W. Jones and CornfieldLabs LLC.
#
# License:
# https://polyformproject.org/licenses/noncommercial/1.0.0
#
# Commercial licensing inquiries:
# cornfieldlabsllc@gmail.com
#
# =============================================================================
# RESEARCH LINEAGE
#
#   Foundations of the Spectral Computer (October 2025)
#   Spectral Device 1.0 (November 2026)
#   Spectral Device 1.0 | Extension I: Spectral SAT
#   Spectral Device 1.0 | Extension II: Spectral Recovery
#
# PURPOSE
#
#   Investigates an alternative application of the Spectral Computer:
#   the reconstruction of corrupted digital information through
#   violation-energy relaxation.
#
#   Rather than requiring a zero-energy state, the recovery engine
#   extracts useful information from nonzero residual-energy states.
#
#   The original spectral relaxation solver remains unchanged.
#
#   An UNKNOWN computational verdict can still contain a useful
#   approximate solution to an information-reconstruction problem.
#
# MATHEMATICAL FRAMEWORK
#
#   Let x represent the original information.
#   Let y represent the corrupted observation.
#   Let a represent a candidate reconstruction.
#
#   D(a,y) = Hamming distance between candidate and observation.
#
#   C(a) = number of violated parity constraints.
#
#   Recovery energy:
#
#       E(a) = D(a,y) + lambda * C(a)
#
#   The relaxation engine attempts to minimize this energy without
#   constructing the complete exponential assignment space.
#
#   The default parity penalty is lambda = 3.
#
# ARCHITECTURE
#
#   1. Synthetic digital information generation
#   2. Independent parity-check metadata
#   3. Controlled stochastic information corruption
#   4. Weighted constraint encoding
#   5. Spectral violation-energy relaxation
#   6. Greedy energy-descent comparison
#   7. Exact nearest-compatible-record comparison
#   8. Independent residual-energy verification
#   9. Information-recovery benchmarking
#  10. Command-line interface
#
# EXPERIMENTAL RESULTS
#
#   Original experiment:
#
#   Records:               300
#   Bits per record:        36
#   Parity constraints:     24
#   Relaxation restarts:     6
#   Steps per restart:     800
#   Parity penalty:          3
#
#   Noise       Raw errors     Recovered errors
#   ------------------------------------------------
#   10%             3.59              1.22
#   20%             7.36              5.56
#   30%            10.54             10.78
#
#   At 10% corruption:
#
#       68/100 records perfectly reconstructed.
#       84/100 records improved.
#       99/100 records satisfied every parity constraint.
#
#   Across all corruption regimes:
#
#       297/300 reconstructed records satisfied every parity constraint.
#
#   The relaxation solver returned UNKNOWN on 298/300 instances,
#   demonstrating that approximate computational states can provide
#   practical reconstruction value.
#
#   Performance deteriorated at 30% corruption.
#
# POTENTIAL APPLICATIONS
#
#   Self-healing digital memory
#   Corrupted archive reconstruction
#   Fault-tolerant sensor networks
#   Communication error recovery
#   Distributed information reconciliation
#   Artificial intelligence memory reconstruction
#   Constraint-guided information restoration
#
# SCOPE
#
#   This is an experimental application of established error-correction
#   principles through the Spectral Computer's relaxation architecture.
#
#   The experiment uses synthetic information and intact parity metadata.
#
#   Satisfying parity constraints does not guarantee recovery of the
#   original information.
#
#   No universal recovery guarantee, computational advantage, or
#   superiority over specialized error-correction algorithms is claimed.
#
#   Exact nearest-compatible-record reconstruction is included solely
#   as a comparison method and may require exponential computation.
#
#   Arbitrary tie-breaking among equally close compatible records can
#   affect measured reconstruction accuracy.
#
# REQUIREMENTS
#
#   Python 3.10 or newer.
#   Python standard library.
#   spectral_sat.py in the same directory.
#
# USAGE
#
#   Default experiment:
#
#       python3 spectral_recovery.py
#
#   Larger experiment:
#
#       python3 spectral_recovery.py --trials 500
#
#   Increased relaxation budget:
#
#       python3 spectral_recovery.py --restarts 20 --steps 4000
#
#   Quick experiment:
#
#       python3 spectral_recovery.py --trials 10
#
# =============================================================================

import argparse
import random
import itertools
import statistics
import time

from spectral_sat import (
    SpectralRelaxationSolver,
    violation_energy,
)


# =============================================================================
# 1. Experimental configuration
# =============================================================================

N = 36

WEIGHT = 3


# =============================================================================
# 2. Parity-check geometry
# =============================================================================

def build_checks(n, seed=17):
    """
    Construct two independently shuffled layers
    of ternary parity constraints.

    Each layer partitions the information into
    groups of three bits.
    """

    rng = random.Random(seed)

    checks = []

    for _ in range(2):

        p = list(range(n))

        rng.shuffle(p)

        checks.extend(

            tuple(p[i:i + 3])

            for i in range(0, n, 3)
        )

    return checks


def parity(x, check):
    """
    Compute the binary parity of a selected
    subset of information.
    """

    return sum(

        x[i]

        for i in check

    ) % 2


# =============================================================================
# 3. Information-to-energy encoding
# =============================================================================

def encode(
    checks,
    syndrome,
    observed,
    weight=WEIGHT
):
    """
    Encode information reconstruction as a weighted
    Boolean constraint system.

    Every observed bit contributes one unit clause.

    Every parity constraint contributes four clauses,
    each repeated according to the parity penalty.

    The resulting violation energy is exactly:

        E(a) = D(a,y) + weight * C(a)
    """

    clauses = [

        {
            i + 1 if b else -(i + 1)
        }

        for i, b in enumerate(observed)
    ]

    for check, rhs in zip(checks, syndrome):

        for bits in itertools.product(
            (0, 1),
            repeat=3
        ):

            if sum(bits) % 2 != rhs:

                clause = {

                    -(i + 1) if b else i + 1

                    for i, b in zip(
                        check,
                        bits
                    )
                }

                clauses.extend(

                    [clause] * weight
                )

    return clauses


# =============================================================================
# 4. Independent exact parity-space reconstruction
# =============================================================================

def exact_candidates(
    checks,
    syndrome,
    n
):
    """
    Construct all records compatible with the
    intact parity metadata.

    Uses Gaussian elimination over GF(2).

    Returns:

        compatible records
        parity matrix rank

    This is an exact comparison method.

    Its candidate enumeration may grow exponentially
    with the null-space dimension.
    """

    rows = [

        [
            sum(1 << i for i in c),
            s
        ]

        for c, s in zip(
            checks,
            syndrome
        )
    ]

    pivots = []

    r = 0

    # -------------------------------------------------------------------------
    # Binary Gaussian elimination
    # -------------------------------------------------------------------------

    for j in range(n):

        k = next(

            (
                k

                for k in range(r, len(rows))

                if (rows[k][0] >> j) & 1
            ),

            None
        )

        if k is None:

            continue

        rows[r], rows[k] = rows[k], rows[r]

        for k in range(len(rows)):

            if (

                k != r

                and (rows[k][0] >> j) & 1
            ):

                rows[k][0] ^= rows[r][0]

                rows[k][1] ^= rows[r][1]

        pivots.append(j)

        r += 1

    # Ensure parity metadata is consistent.

    assert all(

        mask or not rhs

        for mask, rhs in rows
    )

    # -------------------------------------------------------------------------
    # Construct one compatible solution
    # -------------------------------------------------------------------------

    base = sum(

        rhs << j

        for j, (_, rhs) in zip(
            pivots,
            rows
        )
    )

    # -------------------------------------------------------------------------
    # Construct the null-space basis
    # -------------------------------------------------------------------------

    basis = []

    for j in range(n):

        if j in pivots:

            continue

        basis.append(

            (1 << j)

            |

            sum(

                ((mask >> j) & 1) << p

                for p, (mask, _) in zip(
                    pivots,
                    rows
                )
            )
        )

    # -------------------------------------------------------------------------
    # Enumerate all compatible records
    # -------------------------------------------------------------------------

    candidates = [base]

    for b in basis:

        candidates += [

            x ^ b

            for x in candidates
        ]

    return candidates, r


# =============================================================================
# 5. Information representation and distance
# =============================================================================

def int_bits(bits):
    """
    Convert a binary record into an integer.
    """

    return sum(

        int(b) << i

        for i, b in enumerate(bits)
    )


def errors(a, b):
    """
    Hamming distance between two binary records.
    """

    return sum(

        x != y

        for x, y in zip(a, b)
    )


# =============================================================================
# 6. Greedy energy-descent reference
# =============================================================================

def greedy(
    checks,
    syndrome,
    observed,
    weight=WEIGHT
):
    """
    Conventional single-bit greedy energy descent.

    Begins with the corrupted observation and
    repeatedly accepts the greatest available
    immediate energy reduction.

    Terminates at a local energy minimum.
    """

    x = observed[:]

    def energy(a):

        return (

            errors(a, observed)

            +

            weight * sum(

                parity(a, c) != s

                for c, s in zip(
                    checks,
                    syndrome
                )
            )
        )

    e = energy(x)

    while True:

        best = e

        idx = None

        for i in range(len(x)):

            # Temporarily flip one bit.

            x[i] ^= 1

            v = energy(x)

            # Restore the original bit.

            x[i] ^= 1

            if v < best:

                best = v

                idx = i

        # No improving single-bit move exists.

        if idx is None:

            return x

        x[idx] ^= 1

        e = best


# =============================================================================
# 7. Spectral information-recovery experiment
# =============================================================================

def experiment(
    trials=100,
    restarts=6,
    steps=800
):
    """
    Compare four reconstruction approaches:

        1. Uncorrected corrupted information.
        2. Conventional greedy energy descent.
        3. Spectral violation-energy relaxation.
        4. Exact nearest parity-compatible record.

    The original information is used only to
    evaluate reconstruction accuracy.

    It is never supplied to the relaxation solver.
    """

    checks = build_checks(N)

    rng = random.Random(20261128)

    print(
        "=== Spectral Device 1.0 | Extension II ==="
    )

    print(
        "Spectral Recovery: Information Reconstruction"
    )

    print(

        "n", N,

        "checks", len(checks),

        "parity penalty", WEIGHT,

        "budget", restarts, steps,

        flush=True
    )

    # -------------------------------------------------------------------------
    # Evaluate independent corruption regimes.
    # -------------------------------------------------------------------------

    for noise in (
        0.10,
        0.20,
        0.30
    ):

        rows = []

        t0 = time.perf_counter()

        for t in range(trials):

            # -----------------------------------------------------------------
            # Generate original information.
            # -----------------------------------------------------------------

            truth = [

                rng.randrange(2)

                for _ in range(N)
            ]

            # -----------------------------------------------------------------
            # Preserve independent parity metadata.
            # -----------------------------------------------------------------

            syndrome = [

                parity(truth, c)

                for c in checks
            ]

            # -----------------------------------------------------------------
            # Corrupt the original information.
            # -----------------------------------------------------------------

            observed = [

                b ^ (rng.random() < noise)

                for b in truth
            ]

            # -----------------------------------------------------------------
            # Encode the reconstruction energy landscape.
            # -----------------------------------------------------------------

            clauses = encode(

                checks,

                syndrome,

                observed
            )

            # -----------------------------------------------------------------
            # Apply the original Spectral SAT relaxation engine.
            # -----------------------------------------------------------------

            verdict, model, e, stats = (

                SpectralRelaxationSolver(

                    seed=1000 + t,

                    max_restarts=restarts,

                    steps_per_restart=steps

                ).solve(

                    clauses,

                    N
                )
            )

            # Extract the best residual-energy state,
            # including when the verdict is UNKNOWN.

            repaired = [

                int(model[i + 1])

                for i in range(N)
            ]

            # -----------------------------------------------------------------
            # Conventional greedy comparison.
            # -----------------------------------------------------------------

            g = greedy(

                checks,

                syndrome,

                observed
            )

            # -----------------------------------------------------------------
            # Exact parity-compatible reconstruction.
            # -----------------------------------------------------------------

            cand, rank = exact_candidates(

                checks,

                syndrome,

                N
            )

            y = int_bits(observed)

            x = int_bits(truth)

            near = min(

                cand,

                key=lambda z: (

                    z ^ y

                ).bit_count()
            )

            # -----------------------------------------------------------------
            # Independent verification.
            # -----------------------------------------------------------------

            assert x in cand

            assert e == violation_energy(

                clauses,

                model
            )

            def bad(a):

                return sum(

                    parity(a, c) != s

                    for c, s in zip(
                        checks,
                        syndrome
                    )
                )

            # Verify the mathematical equivalence of
            # clause violations and reconstruction energy.

            assert e == (

                errors(repaired, observed)

                +

                WEIGHT * bad(repaired)
            )

            # -----------------------------------------------------------------
            # Record experimental measurements.
            # -----------------------------------------------------------------

            rows.append(

                (

                    errors(observed, truth),

                    errors(g, truth),

                    errors(repaired, truth),

                    (near ^ x).bit_count(),

                    bad(observed),

                    bad(g),

                    bad(repaired),

                    verdict == "SAT",

                    e,

                    errors(observed, repaired)
                )
            )

        # ---------------------------------------------------------------------
        # Calculate experimental averages.
        # ---------------------------------------------------------------------

        means = [

            statistics.mean(c)

            for c in zip(*rows)
        ]

        # ---------------------------------------------------------------------
        # Report corruption level and reconstruction space.
        # ---------------------------------------------------------------------

        print(

            f"noise={noise:.0%} "

            f"rank={rank} "

            f"compatible_records={len(cand)}"
        )

        # ---------------------------------------------------------------------
        # Report reconstruction accuracy.
        # ---------------------------------------------------------------------

        print(

            f"  mean errors: "

            f"raw={means[0]:.2f} "

            f"greedy={means[1]:.2f} "

            f"spectral={means[2]:.2f} "

            f"exact-nearest={means[3]:.2f}"
        )

        # ---------------------------------------------------------------------
        # Report perfect information recovery.
        # ---------------------------------------------------------------------

        print(

            "  perfect recovery "

            "(raw, greedy, spectral, exact-nearest): "

            f"{[sum(r[i] == 0 for r in rows) for i in range(4)]}"
        )

        # ---------------------------------------------------------------------
        # Report parity consistency and computational outcomes.
        # ---------------------------------------------------------------------

        print(

            f"  spectral parity-clean="

            f"{sum(r[6] == 0 for r in rows)}/{trials} "

            f"improved="

            f"{sum(r[2] < r[0] for r in rows)}/{trials} "

            f"SAT="

            f"{sum(r[7] for r in rows)}/{trials}; "

            f"elapsed="

            f"{time.perf_counter() - t0:.2f}s",

            flush=True
        )


# =============================================================================
# 8. Command-line interface
# =============================================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description=(

            "Spectral Device 1.0 | Extension II: "

            "Spectral Recovery"
        )
    )

    parser.add_argument(

        "--trials",

        type=int,

        default=100,

        help="number of records per corruption regime"
    )

    parser.add_argument(

        "--restarts",

        type=int,

        default=6,

        help="spectral relaxation restarts per record"
    )

    parser.add_argument(

        "--steps",

        type=int,

        default=800,

        help="relaxation steps per restart"
    )

    args = parser.parse_args()

    if (

        args.trials < 1

        or args.restarts < 1

        or args.steps < 0
    ):

        parser.error(

            "trials and restarts must be positive; "

            "steps must be nonnegative"
        )

    experiment(

        args.trials,

        args.restarts,

        args.steps
    )


# =============================================================================
# END OF SPECTRAL DEVICE 1.0 | EXTENSION II: SPECTRAL RECOVERY
#
# Information reconstruction through violation-energy relaxation.
#
# Computation does not always require a zero-energy state to produce
# a useful result. Residual-energy states can contain valuable
# approximate solutions.
#
# Robert W. Jones
# CornfieldLabs LLC
# November 2026
#
# Original: Foundations of the Spectral Computer (October 2025)
# DOI: 10.17605/OSF.IO/4VPUF
#
# Copyright 2026 Robert W. Jones and CornfieldLabs LLC.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright 2026 Robert W. Jones and CornfieldLabs LLC.
#
# https://polyformproject.org/licenses/noncommercial/1.0.0
#
# Commercial licensing inquiries:
# cornfieldlabsllc@gmail.com
# =============================================================================
