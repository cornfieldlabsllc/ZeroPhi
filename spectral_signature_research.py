#!/usr/bin/env python3
# =============================================================================
# Spectral Device 1.0 | Extension I: Spectral SAT
# Companion Research Module: Energy-Signature Scaling Experiment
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
# SAT extension: spectral_sat.py
# Companion experiment: spectral_signature_research.py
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
#   Energy-Signature Scaling Research Module
#
# RESEARCH QUESTION
#
#   Does the violation-energy relaxation of spectral_sat.py leave a
#   statistically separable signature on UNSAT versus satisfiable
#   but unsolved random 3-SAT instances near the hardness phase
#   transition (m/n approximately 4.26)?
#
#   Does that separation sharpen or wash out as n grows?
#
#   This is the experimental core of the proposed non-natural
#   complexity measure research program.
#
#   If a relaxation-derived feature increasingly separates SAT from
#   UNSAT as the problem size grows, that feature becomes a candidate
#   for further mathematical investigation.
#
#   Statistical separation alone does not establish a universal
#   complexity measure, exact decision procedure, or P = NP.
#
# EXPERIMENTAL DESIGN
#
#   1. Generate random 3-SAT instances near the phase transition.
#
#   2. Establish independent SAT/UNSAT ground truth using a
#      counter-based complete DPLL reference solver.
#
#   3. Apply a fixed or size-dependent relaxation budget.
#
#   4. Separate verified SAT solutions from unresolved instances.
#
#   5. Extract scalar and restart-history energy features.
#
#   6. Measure statistical separation between missed SAT and
#      UNSAT instances.
#
#   7. Investigate how separation changes with problem size.
#
#   8. Investigate frequency-domain features of the residual history.
#
# VERIFICATION INVARIANTS
#
#   A verified zero-energy assignment establishes SAT.
#
#   Budget exhaustion remains UNKNOWN.
#
#   Any disagreement between a relaxation SAT verdict and the
#   reference UNSAT verdict aborts the experiment.
#
#   Ground-truth timeouts are recorded separately and are never
#   classified as UNSAT.
#
#   Every reference SAT model is checked against the original formula.
#
# PREVIOUSLY REPORTED EXPERIMENTAL FINDINGS
#
#   Fixed budget: 2 restarts x 250 steps.
#   Reported AUC peaks near 0.70 at n=70, then plateaus near 0.63.
#
#   Size-dependent budget: 4 restarts x 5n steps.
#   Reported AUC increases from 0.559 at n=40 to 0.759 at n=100.
#
#   Adaptive clause weighting enabled.
#   No false SAT results reported.
#
#   These historical experimental findings require independent
#   reproduction before being treated as established scaling results.
#
# REFERENCE SOLVER CORRECTION
#
#   Counter-based DPLL v2 includes initial unit propagation and
#   chronological backtracking after immediate decision conflicts.
#
#   The original implementation could incorrectly classify certain
#   satisfiable short or sparse formulas as UNSAT.
#
#   The corrected implementation addresses this failure.
#
# REQUIREMENTS
#
#   Place this file alongside spectral_sat.py.
#
#   Python 3 standard library only.
#   No NumPy required.
#   No external SAT solver required.
#
#   Wall-clock timeout uses POSIX SIGALRM.
#
# USAGE
#
#   Fixed-budget scaling:
#
#   python3 spectral_signature_research.py sweep \
#       --sizes 40 55 70 --trials 100
#
#   Weighted fixed-budget scaling:
#
#   python3 spectral_signature_research.py sweep \
#       --sizes 40 55 70 85 100 \
#       --trials 100 --weighting
#
#   Size-dependent scaling:
#
#   python3 spectral_signature_research.py sweep \
#       --sizes 40 55 70 85 100 \
#       --trials 100 --weighting \
#       --restarts 4 --steps-per-var 5
#
#   Detailed feature analysis:
#
#   python3 spectral_signature_research.py one \
#       --n 70 --trials 120 --features
#
#   Frequency-domain analysis:
#
#   python3 spectral_signature_research.py spectral \
#       --n 70 --trials 120 --restarts 32
#
# SCOPE
#
#   Residual histories record restart endpoints, not individual flips.
#
#   Threshold accuracies are fitted and evaluated on the same sample.
#
#   Ground-truth timeouts may introduce selection bias.
#
#   Fourier features from short histories may contain aliased bins.
#
#   AUC measurements are descriptive statistical evidence, not
#   mathematical certificates of unsatisfiability.
# =============================================================================

import argparse
import math
import random
import signal
import statistics as st
import sys
import time

from spectral_sat import (
    SpectralRelaxationSolver,
    dpll_solve,
    _signature,
)

RATIO = 4.26


# =============================================================================
# 1. Ground-truth labeling with a wall-clock timeout
# =============================================================================

class _DpllTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _DpllTimeout()


def enable_dpll_timeout():
    signal.signal(signal.SIGALRM, _alarm)


# =============================================================================
# 2. Fast counter-based DPLL reference solver
# =============================================================================
#
# Counter-based DPLL v2.
#
# Original reported validation:
#
#   4875/4875 sparse and mixed-width formula comparisons.
#   1000/1000 dense random 3-SAT comparisons.
#   20/20 agreement with the original DPLL at n=100.
#
#   Approximately 22x reported speed improvement at n=100.
#
# These historical measurements have not all been independently reproduced.
#
# v2 corrections:
#
#   Initial unit-clause propagation.
#   Atomic occurrence-counter updates.
#   Immediate conflict detection.
#   Chronological backtracking.
#   Correct handling of conflicting decision flips.
# =============================================================================

def fdpll(clauses, n):
    """
    Return a satisfying assignment dictionary,
    or False if the formula is UNSAT.
    """

    from collections import deque

    cl = [list(c) for c in clauses]
    m = len(cl)

    val = [0] * (n + 1)

    nsat = [0] * m

    nunass = [
        len(c)
        for c in cl
    ]

    occ = {}

    for i, c in enumerate(cl):

        for l in c:

            occ.setdefault(l, []).append(i)

    trail = []

    state = {
        "sat_count": 0
    }

    forced = deque()

    # Seed initial unit clauses.

    for i, c in enumerate(cl):

        if len(c) == 1:

            forced.append(i)

    def assign(v, b, is_dec):

        # Atomic update: update every occurrence
        # before reporting a conflict.

        val[v] = b

        trail.append(
            (v, b, is_dec)
        )

        conflict = False

        for l, satisfied in (
            (v, b == 1),
            (-v, b == -1)
        ):

            for i in occ.get(l, ()):

                if satisfied:

                    if nsat[i] == 0:

                        state["sat_count"] += 1

                    nsat[i] += 1

                else:

                    nunass[i] -= 1

                    if nsat[i] == 0:

                        if nunass[i] == 0:

                            conflict = True

                        elif nunass[i] == 1:

                            forced.append(i)

        return not conflict

    def undo_to(mark):

        while len(trail) > mark:

            v, b, _ = trail.pop()

            val[v] = 0

            for l, was_sat in (
                (v, b == 1),
                (-v, b == -1)
            ):

                for i in occ.get(l, ()):

                    if was_sat:

                        nsat[i] -= 1

                        if nsat[i] == 0:

                            state["sat_count"] -= 1

                    else:

                        nunass[i] += 1

                        if (
                            nsat[i] == 0
                            and nunass[i] == 1
                        ):

                            forced.append(i)

    def propagate():

        while forced:

            i = forced.popleft()

            if nsat[i] != 0 or nunass[i] != 1:

                continue

            for l in cl[i]:

                v = abs(l)

                if val[v] == 0:

                    if not assign(
                        v,
                        1 if l > 0 else -1,
                        False
                    ):

                        forced.clear()

                        return False

                    if state["sat_count"] == m:

                        return {
                            v2: (
                                val[v2] == 1
                                if val[v2] != 0
                                else False
                            )
                            for v2 in range(1, n + 1)
                        }

                    break

        return True

    def backtrack():

        # Chronological backtracking.
        #
        # Undo to the most recent True decision
        # and attempt its False branch.
        #
        # Return False only after exhausting
        # the remaining decision tree.

        while trail:

            mark = len(trail) - 1

            v, b, is_dec = trail[mark]

            undo_to(mark)

            if is_dec and b == 1:

                if assign(v, -1, True):

                    return True

                # A conflicting flip must also
                # trigger further backtracking.

        return False

    while True:

        ok = propagate()

        if ok and state["sat_count"] == m:

            return {
                v: (
                    val[v] == 1
                    if val[v] != 0
                    else False
                )
                for v in range(1, n + 1)
            }

        if not ok:

            if not backtrack():

                return False

            continue

        score = {}

        any_unsat = False

        for i in range(m):

            if nsat[i] == 0:

                any_unsat = True

                for l in cl[i]:

                    v = abs(l)

                    if val[v] == 0:

                        s = score.get(
                            v,
                            (0, 0)
                        )

                        score[v] = (
                            s[0] + (l > 0),
                            s[1] + (l < 0)
                        )

        if not any_unsat:

            return {
                v: (
                    val[v] == 1
                    if val[v] != 0
                    else False
                )
                for v in range(1, n + 1)
            }

        if not score:

            # A standing violated clause is
            # not an immediate global UNSAT proof.
            #
            # Backtrack through remaining choices.

            if not backtrack():

                return False

            continue

        v = max(
            score,
            key=lambda x: (
                score[x][0] * score[x][1]
                + score[x][0]
                + score[x][1]
            )
        )

        if not assign(v, 1, True):

            # Immediate decision conflict.
            #
            # Never continue making decisions on
            # top of a conflicted assignment.

            if not backtrack():

                return False

            continue


def label(clauses, n, cap_seconds):
    """
    Independent ground-truth labeling.

    Returns:

        True  : SAT
        False : UNSAT
        None  : timeout

    Every returned satisfying assignment is verified.
    """

    if (
        not math.isfinite(cap_seconds)
        or cap_seconds <= 0
    ):

        raise ValueError(
            "DPLL timeout must be finite and positive"
        )

    signal.setitimer(
        signal.ITIMER_REAL,
        cap_seconds
    )

    try:

        model = fdpll(
            clauses,
            n
        )

    except _DpllTimeout:

        return None

    finally:

        signal.setitimer(
            signal.ITIMER_REAL,
            0
        )

    if model is False:

        return False

    if not all(
        any(
            (l > 0) == model[abs(l)]
            for l in c
        )
        for c in clauses
    ):

        raise AssertionError(
            "fdpll returned an invalid model"
        )

    return True


# =============================================================================
# 3. Random 3-SAT instance generation
# =============================================================================

def random_3sat(n, m, seed):
    """
    Uniform random 3-SAT.

    Each clause contains exactly three
    distinct variables.
    """

    rng = random.Random(seed)

    clauses = []

    for _ in range(m):

        vs = rng.sample(
            range(1, n + 1),
            3
        )

        clauses.append(
            set(
                v if rng.random() < 0.5 else -v
                for v in vs
            )
        )

    return clauses


# =============================================================================
# 4. Residual-energy feature extraction
# =============================================================================

def features_from_stats(stats, m):
    """
    Scalar and restart-history features.

    min:
        Minimum violation energy reached.

    norm:
        Minimum violation energy divided by
        the number of clauses.

    mean:
        Mean residual energy across restart endpoints.

    final:
        Residual energy at the final restart endpoint.

    std:
        Population standard deviation of restart
        residual energies.

    drift:
        Net residual-energy change across restarts.
    """

    h = stats["residual_energies"]

    return {

        "min": stats["min_residual"],

        "norm": (
            stats["min_residual"] / m
        ),

        "mean": (
            sum(h) / len(h)
            if h
            else 0.0
        ),

        "final": (
            h[-1]
            if h
            else 0.0
        ),

        "std": (
            st.pstdev(h)
            if len(h) > 1
            else 0.0
        ),

        "drift": (
            (h[-1] - h[0]) / len(h)
            if h
            else 0.0
        )
    }


# =============================================================================
# 5. Relaxation experiment at a single problem size
# =============================================================================

def run_size(
    n,
    trials,
    restarts,
    steps,
    weighting,
    seed_base,
    dpll_cap=25.0
):
    """
    Execute one size point.

    Collect separate feature distributions for:

        Missed satisfiable instances.
        Unsatisfiable instances.

    Verified SAT and reference timeouts are
    reported independently.
    """

    m = int(n * RATIO)

    sat_feats = []

    unsat_feats = []

    solved_sat = 0

    unlabeled = 0

    for t in range(trials):

        seed = seed_base + t

        clauses = random_3sat(
            n,
            m,
            seed
        )

        truth = label(
            clauses,
            n,
            dpll_cap
        )

        if truth is None:

            unlabeled += 1

            continue

        verdict, _model, _energy, stats = (
            SpectralRelaxationSolver(
                seed=seed,
                max_restarts=restarts,
                steps_per_restart=steps,
                weighting=weighting
            ).solve(
                clauses,
                n
            )
        )

        # Any false SAT disagreement aborts the run.

        if verdict == "SAT" and not truth:

            raise AssertionError(
                f"FALSE SAT at n={n} seed={seed}: "
                "relaxation claimed a satisfying model "
                "on a DPLL-labeled UNSAT instance."
            )

        if truth and verdict == "SAT":

            solved_sat += 1

            # Verified SAT has zero residual energy.
            # Exclude it from the unresolved classes.

            continue

        f = features_from_stats(
            stats,
            m
        )

        (
            sat_feats
            if truth
            else unsat_feats
        ).append(f)

    return {

        "n": n,

        "m": m,

        "sat": sat_feats,

        "unsat": unsat_feats,

        "solved_sat": solved_sat,

        "unlabeled": unlabeled
    }


# =============================================================================
# 6. Statistical separation analysis
# =============================================================================

FEATURE_KEYS = [

    "min",

    "norm",

    "mean",

    "final",

    "std",

    "drift"
]


def analyze(result, verbose=False):
    """
    Calculate rank-based AUC and descriptive
    threshold accuracy for each feature.

    AUC = 0.5:
        No directional rank separation.

    AUC = 1.0:
        Perfect directional rank separation
        on the observed sample.

    AUC is not a proof of exact SAT decidability.
    """

    sat = result["sat"]

    unsat = result["unsat"]

    out = {}

    for k in FEATURE_KEYS:

        s = [
            f[k]
            for f in sat
        ]

        u = [
            f[k]
            for f in unsat
        ]

        out[k] = (
            _signature(s, u)
            if s and u
            else None
        )

    if verbose and sat and unsat:

        for k in FEATURE_KEYS:

            if out[k]:

                s = [
                    f[k]
                    for f in sat
                ]

                u = [
                    f[k]
                    for f in unsat
                ]

                print(

                    f"    {k:>6}: "

                    f"missedSAT mean "
                    f"{sum(s)/len(s):8.4f}  "

                    f"UNSAT mean "
                    f"{sum(u)/len(u):8.4f}  "

                    f"AUC "
                    f"{out[k]['auc']:.3f}  "

                    f"acc "
                    f"{out[k]['accuracy']:.3f}"
                )

    return out


# =============================================================================
# 7. Frequency-domain residual-energy features
# =============================================================================
#
# Previously reported at n=70:
#
#   120 instances.
#   Frequency-derived AUC approximately 0.50-0.53.
#
# Included for reproducibility of the reported negative result.
#
# IMPORTANT:
#
#   The residual history contains restart endpoints.
#
#   Short histories cannot support eight independent
#   nonzero Fourier frequency bins.
#
#   The original Fourier features are preserved for
#   historical comparison, including their aliasing limitation.
#
#   These results do not establish an absence of frequency
#   information in the complete relaxation dynamics.
# =============================================================================

def dft_band_powers(h, kmax=8):
    """
    Legacy discrete Fourier power features.

    Returns powers for bins 1 through kmax.

    Frequencies may alias when kmax >= len(h).
    """

    N = len(h)

    mu = sum(h) / N

    x = [
        v - mu
        for v in h
    ]

    out = []

    for k in range(1, kmax + 1):

        re = sum(

            x[t] * math.cos(
                2 * math.pi * k * t / N
            )

            for t in range(N)
        )

        im = sum(

            x[t] * math.sin(
                2 * math.pi * k * t / N
            )

            for t in range(N)
        )

        out.append(

            (re * re + im * im) / N
        )

    tot = (

        sum(v * v for v in x)

        + 1e-12
    )

    return out, tot


def spectral_features(stats, m):
    """
    Extract frequency-domain and restart-history
    features for statistical investigation.
    """

    h = stats["residual_energies"]

    N = len(h)

    P, tot = dft_band_powers(h)

    p = [

        v / tot

        for v in P
    ]

    specent = -sum(

        q * math.log(q + 1e-12)

        for q in p
    )

    mu = sum(h) / N

    num = sum(

        (h[t] - mu)
        * (h[t + 1] - mu)

        for t in range(N - 1)
    )

    den = (

        sum(

            (v - mu) ** 2

            for v in h
        )

        + 1e-12
    )

    return {

        "norm": (
            stats["min_residual"] / m
        ),

        "lowfreq": (
            P[0] + P[1]
        ),

        "specent": specent,

        "ac1": (
            num / den
        ),

        "levels": (
            len(set(h))
        ),

        "ttb": (
            (h.index(min(h)) + 1) / N
        )
    }


SPECTRAL_KEYS = [

    "norm",

    "lowfreq",

    "specent",

    "ac1",

    "levels",

    "ttb"
]


# =============================================================================
# 8. Multi-size scaling experiment
# =============================================================================

def mode_sweep(args):

    enable_dpll_timeout()

    budget = (

        str(args.steps)

        if args.steps_per_var is None

        else f"{args.steps_per_var}*n"
    )

    print(

        f"ratio={RATIO}  "

        f"budget={args.restarts}x({budget})  "

        f"weighting={args.weighting}  "

        f"trials/size={args.trials}  "

        f"seed_base={args.seed}"
    )

    hdr = (

        f"{'n':>4} "

        f"{'m':>5} "

        f"{'UNSAT':>6} "

        f"{'missSAT':>8} "

        f"{'slvSAT':>7} "

        f"{'unlab':>6} "

        f"{'AUC_min':>8} "

        f"{'AUC_norm':>9}"
    )

    print(hdr)

    rows = []

    for n in args.sizes:

        t0 = time.time()

        steps = (

            args.steps

            if args.steps_per_var is None

            else args.steps_per_var * n
        )

        r = run_size(

            n,

            args.trials,

            args.restarts,

            steps,

            args.weighting,

            args.seed,

            dpll_cap=args.dpll_cap
        )

        a = analyze(r)

        auc_min = (

            a["min"]["auc"]

            if a["min"]

            else float("nan")
        )

        auc_norm = (

            a["norm"]["auc"]

            if a["norm"]

            else float("nan")
        )

        rows.append(
            (n, auc_norm)
        )

        print(

            f"{n:>4} "

            f"{r['m']:>5} "

            f"{len(r['unsat']):>6} "

            f"{len(r['sat']):>8} "

            f"{r['solved_sat']:>7} "

            f"{r['unlabeled']:>6} "

            f"{auc_min:>8.3f} "

            f"{auc_norm:>9.3f}  "

            f"[{time.time()-t0:.0f}s]"
        )

    # Exclude undefined AUC values.

    rows = [

        (n, auc)

        for n, auc in rows

        if math.isfinite(auc)
    ]

    if len(
        {n for n, _ in rows}
    ) >= 2:

        xs = [

            p[0]

            for p in rows
        ]

        ys = [

            p[1]

            for p in rows
        ]

        mx = sum(xs) / len(xs)

        my = sum(ys) / len(ys)

        slope = (

            sum(

                (x - mx) * (y - my)

                for x, y in rows
            )

            /

            sum(

                (x - mx) ** 2

                for x in xs
            )
        )

        print(

            f"\nAUC(norm) vs n slope: "

            f"{slope:+.5f} "

            f"({'sharpening' if slope > 0 else 'washing out'}); "

            "AUC is descriptive, not a "

            "complexity-theoretic result."
        )


# =============================================================================
# 9. Frequency-domain experimental mode
# =============================================================================

def mode_spectral(args):
    """
    Investigate frequency and restart-history features.

    Reproduces the original experiment structure
    without treating its reported negative result
    as a mathematical theorem.
    """

    enable_dpll_timeout()

    m = int(args.n * RATIO)

    sat_f = []

    unsat_f = []

    for t in range(args.trials):

        seed = args.seed + t

        clauses = random_3sat(

            args.n,

            m,

            seed
        )

        truth = label(

            clauses,

            args.n,

            args.dpll_cap
        )

        if truth is None:

            continue

        verdict, _model, _e, stats = (

            SpectralRelaxationSolver(

                seed=seed,

                max_restarts=args.restarts,

                steps_per_restart=args.steps,

                weighting=args.weighting

            ).solve(

                clauses,

                args.n
            )
        )

        if verdict == "SAT" and not truth:

            raise AssertionError(

                f"FALSE SAT seed={seed}"
            )

        if truth and verdict == "SAT":

            continue

        f = spectral_features(

            stats,

            m
        )

        (

            sat_f

            if truth

            else unsat_f

        ).append(f)

    print(

        f"n={args.n} "

        f"UNSAT={len(unsat_f)} "

        f"missedSAT={len(sat_f)}"
    )

    if args.restarts < 17:

        print(

            "NOTE: short restart history; "

            "legacy DFT bins are not independent."
        )

    for k in SPECTRAL_KEYS:

        if sat_f and unsat_f:

            s = [

                f[k]

                for f in sat_f
            ]

            u = [

                f[k]

                for f in unsat_f
            ]

            r = _signature(

                s,

                u
            )

            print(

                f"  {k:>8}: "

                f"SATmean "
                f"{sum(s)/len(s):8.4f} "

                f"UNSATmean "
                f"{sum(u)/len(u):8.4f}  "

                f"AUC {r['auc']:.3f} "

                f"acc {r['accuracy']:.3f}"
            )


# =============================================================================
# 10. Detailed single-size experimental mode
# =============================================================================

def mode_one(args):

    enable_dpll_timeout()

    t0 = time.time()

    r = run_size(

        args.n,

        args.trials,

        args.restarts,

        args.steps,

        args.weighting,

        args.seed,

        dpll_cap=args.dpll_cap
    )

    a = analyze(

        r,

        verbose=args.features
    )

    print(

        f"n={r['n']} "

        f"m={r['m']} "

        f"UNSAT={len(r['unsat'])} "

        f"missedSAT={len(r['sat'])} "

        f"solvedSAT={r['solved_sat']} "

        f"unlabeled={r['unlabeled']} "

        f"[{time.time()-t0:.0f}s]"
    )

    for k in FEATURE_KEYS:

        if a[k]:

            print(

                f"  {k:>6}: "

                f"AUC {a[k]['auc']:.3f}  "

                f"threshold "
                f"{a[k]['threshold']:.5g}  "

                f"acc {a[k]['accuracy']:.3f}"
            )

        else:

            print(

                f"  {k:>6}: "

                "(a class is empty)"
            )


# =============================================================================
# 11. Command-line interface
# =============================================================================

def main():

    p = argparse.ArgumentParser(

        description=(

            "Spectral Device 1.0 | "

            "Energy-Signature Scaling Research Module"
        )
    )

    sub = p.add_subparsers(

        dest="cmd",

        required=True
    )

    def common(sp):

        sp.add_argument(

            "--trials",

            type=int,

            default=100
        )

        sp.add_argument(

            "--restarts",

            type=int,

            default=2
        )

        sp.add_argument(

            "--steps",

            type=int,

            default=250
        )

        sp.add_argument(

            "--weighting",

            action="store_true",

            help="enable adaptive clause weighting"
        )

        sp.add_argument(

            "--seed",

            type=int,

            default=200001
        )

        sp.add_argument(

            "--dpll-cap",

            type=float,

            default=25.0,

            help=(

                "seconds allowed for ground-truth "

                "DPLL per instance"
            )
        )

    # -------------------------------------------------------------------------
    # Multi-size scaling
    # -------------------------------------------------------------------------

    sp = sub.add_parser(

        "sweep",

        help="run several sizes and print AUC trend"
    )

    sp.add_argument(

        "--sizes",

        type=int,

        nargs="+",

        required=True
    )

    common(sp)

    sp.add_argument(

        "--steps-per-var",

        type=int,

        default=None,

        help=(

            "override fixed steps with "

            "this multiplier times n"
        )
    )

    sp.set_defaults(

        func=mode_sweep
    )

    # -------------------------------------------------------------------------
    # Detailed single-size analysis
    # -------------------------------------------------------------------------

    sp = sub.add_parser(

        "one",

        help="single size with detailed feature report"
    )

    sp.add_argument(

        "--n",

        type=int,

        required=True
    )

    sp.add_argument(

        "--features",

        action="store_true",

        help="print per-feature class means"
    )

    common(sp)

    sp.set_defaults(

        func=mode_one
    )

    # -------------------------------------------------------------------------
    # Frequency-domain analysis
    # -------------------------------------------------------------------------

    sp = sub.add_parser(

        "spectral",

        help="investigate frequency-domain features"
    )

    sp.add_argument(

        "--n",

        type=int,

        required=True
    )

    common(sp)

    sp.set_defaults(

        func=mode_spectral
    )

    args = p.parse_args()

    # -------------------------------------------------------------------------
    # Validate experiment parameters.
    # -------------------------------------------------------------------------

    if (

        args.cmd == "sweep"

        and args.steps_per_var is not None

        and args.steps_per_var < 0
    ):

        p.error(

            "steps-per-var must be nonnegative"
        )

    if (

        args.trials < 1

        or args.restarts < 1

        or args.steps < 0
    ):

        p.error(

            "trials and restarts must be positive; "

            "steps must be nonnegative"
        )

    if (

        not math.isfinite(args.dpll_cap)

        or args.dpll_cap <= 0
    ):

        p.error(

            "DPLL timeout must be finite and positive"
        )

    if any(

        n < 3

        for n in (

            args.sizes

            if args.cmd == "sweep"

            else [args.n]
        )
    ):

        p.error(

            "random 3-SAT requires n >= 3"
        )

    args.func(args)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    main()


# =============================================================================
# END OF ENERGY-SIGNATURE SCALING RESEARCH MODULE
#
# Spectral Device 1.0 | Extension I: Spectral SAT
#
# Computation through violation-energy relaxation.
# Residual energy as an experimental computational signature.
# Independent mathematical verification.
# Reproducible investigation of computational scaling.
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
