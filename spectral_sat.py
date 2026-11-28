#!/usr/bin/env python3
# =============================================================================
# Spectral Device 1.0 | Extension I: Spectral SAT
# Real-Formula Violation-Energy Relaxation Toolkit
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
# Companion implementation: spectral_sat.py
#
# Copyright 2026 Robert W. Jones and CornfieldLabs LLC.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright 2026 Robert W. Jones and CornfieldLabs LLC.
#
# License:
# https://polyformproject.org/licenses/noncommercial/1.0.0
#
# Commercial licensing:
# CornfieldLabsllc@gmail.com
#
# =============================================================================
# RESEARCH LINEAGE
#
#   Foundations of the Spectral Computer (October 2025)
#   Spectral Device 1.0 (November 2026)
#   Spectral Device 1.0 | Extension I: Spectral SAT (November 2026)
#
#   This extension develops the computational branch of the original
#   Spectral Computer architecture, transitioning from violation-histogram
#   computation to direct formula-level violation-energy relaxation.
#
# PURPOSE
#
#   Supplements, rather than replaces, the original Spectral Device.
#
#   Operates directly on CNF clauses using violation-energy relaxation,
#   without constructing the full violation histogram over 2^n assignments.
#
#   The parent implementation remains unchanged.
#
# ARCHITECTURE
#
#   1. DIMACS CNF parser and model verification
#   2. Annealing-inspired violation-energy relaxation
#   3. Adaptive clause weighting across independent restarts
#   4. Independent, complete DPLL reference solver
#   5. Random 3-SAT generation near the phase transition
#   6. Benchmark harness and reproducible self-tests
#   7. Structured mathematical instances:
#      graph coloring, parity and pigeonhole principles
#   8. Optional PySAT/CaDiCaL ground truth with DPLL fallback
#   9. Residual-energy calibration and statistical signatures
#  10. Command-line interface
#
# COMPUTATIONAL REGIME
#
#   E(a) = number of violated clauses.
#
#   Computation proceeds through local relaxation of violation energy.
#   A verified zero-energy assignment certifies satisfiability.
#
#   Exhausting the relaxation budget returns UNKNOWN, not UNSAT.
#
#   Fixed-budget relaxation has polynomial computational cost in the
#   explicit problem dimensions. Universal polynomial-time convergence
#   has not been established.
#
#   The independent reference solver remains complete, with worst-case
#   exponential computational cost.
#
#   This companion is a software heuristic, not a hardware fidelity test.
#
# VALIDATION
#
#   T1: DIMACS parsing and malformed-input rejection
#   T2: Seven mathematical hand cases
#   T3: Final-step SAT detection and zero-budget UNKNOWN
#   T4: 512 exhaustive two-variable formula comparisons
#   T5: 300 randomized formula comparisons against brute force
#   T6: Deterministic reproducibility
#   T7: Structured instances and exhaustive ternary parity encoding
#   T8: Adaptive clause weighting and semantic preservation
#   T9: Residual-energy calibration thresholds and AUC ties
#
# USAGE
#
#   python3 spectral_sat.py selftest
#
#   python3 spectral_sat.py solve instance.cnf
#   python3 spectral_sat.py solve instance.cnf --verify
#   python3 spectral_sat.py solve instance.cnf --weighting
#   python3 spectral_sat.py solve instance.cnf --restarts 80 --steps 8000
#
#   python3 spectral_sat.py bench
#   python3 spectral_sat.py bench --quick
#   python3 spectral_sat.py bench --quick --weighting
#   python3 spectral_sat.py bench --sizes 10 15 20 25 30 --trials 5
#
#   python3 spectral_sat.py structured
#   python3 spectral_sat.py structured --weighting
#
#   python3 spectral_sat.py calibrate --n 30 --trials 20
#
# DEPENDENCIES
#
#   Python 3 standard library.
#
#   Optional: python-sat for accelerated independent ground truth.
#
#   pip install python-sat
#
#   No external dependency is required for the relaxation engine.
# =============================================================================

import argparse
import itertools
import math
import random
import time
from pathlib import Path


# =============================================================================
# 1. CNF parsing and verification
# =============================================================================

def normalize_cnf(clauses, n_vars):
    """Copy CNF into sets of signed, one-based integer literals."""

    if type(n_vars) is not int or n_vars < 0:
        raise ValueError(
            "n_vars must be a nonnegative integer"
        )

    result = []

    for clause in clauses:

        raw = list(clause)

        if any(
            type(lit) is not int
            or not 1 <= abs(lit) <= n_vars
            for lit in raw
        ):
            raise ValueError(
                "literal must be a nonzero integer "
                "within variable range"
            )

        result.append(set(raw))

    return result


def parse_dimacs(text):
    """
    Parse DIMACS, including multiline, multiple-per-line
    and empty clauses.

    A header is optional for simple literal streams.
    When present, variable and clause counts are enforced.
    A zero terminates each clause.
    """

    declared = None
    clauses = []
    pending = []
    largest = 0
    started = False

    for line_no, raw in enumerate(text.splitlines(), 1):

        line = raw.strip()

        if not line or line.startswith("c"):
            continue

        if line.startswith("%"):
            break

        if line.startswith("p"):

            fields = line.split()

            if (
                declared is not None
                or started
                or len(fields) != 4
                or fields[:2] != ["p", "cnf"]
            ):
                raise ValueError(
                    f"line {line_no}: invalid or "
                    "misplaced DIMACS header"
                )

            n, m = map(int, fields[2:])

            if n < 0 or m < 0:
                raise ValueError(
                    f"line {line_no}: negative header count"
                )

            declared = (n, m)
            continue

        started = True

        for token in line.split():

            try:
                lit = int(token)

            except ValueError as exc:
                raise ValueError(
                    f"line {line_no}: invalid literal {token!r}"
                ) from exc

            if lit == 0:

                clauses.append(set(pending))
                pending.clear()

            else:

                largest = max(largest, abs(lit))

                if (
                    declared is not None
                    and abs(lit) > declared[0]
                ):
                    raise ValueError(
                        f"line {line_no}: literal exceeds "
                        "declared variable count"
                    )

                pending.append(lit)

    if pending:
        raise ValueError(
            "unterminated DIMACS clause (missing 0)"
        )

    if declared is not None:

        n, m = declared

        if len(clauses) != m:
            raise ValueError(
                f"expected {m} clauses, found {len(clauses)}"
            )

        return n, clauses

    return largest, clauses


def clause_satisfied(clause, assignment):

    return any(
        abs(lit) in assignment
        and assignment[abs(lit)] == (lit > 0)
        for lit in clause
    )


def violation_energy(clauses, assignment):

    return sum(
        not clause_satisfied(c, assignment)
        for c in clauses
    )


def verify_model(clauses, n_vars, assignment):

    return (
        isinstance(assignment, dict)
        and all(
            type(assignment.get(v)) is bool
            for v in range(1, n_vars + 1)
        )
        and violation_energy(clauses, assignment) == 0
    )


def model_to_dimacs(assignment):

    return {
        v: v if val else -v
        for v, val in sorted(assignment.items())
    }


# =============================================================================
# 2. Spectral violation-energy relaxation
# =============================================================================

class SpectralRelaxationSolver:
    """
    Clause-directed, annealing-inspired local search.

    Returns:
        verdict
        best_assignment
        best_energy
        statistics

    SAT requires a verified zero-energy model.
    Budget exhaustion returns UNKNOWN.

    The proposal distribution selects a violated clause
    and is asymmetric. Exponential uphill acceptance
    is not a claim of exact Gibbs sampling.

    With L total literal occurrences, R restarts,
    S steps per restart and m clauses, a conservative
    worst-case time bound is:

        O(R * (n + L + S * (L + 1)) + n * m)

    after preprocessing, for formulas without empty clauses.

    The n*m term covers snapshots of strictly improving
    assignments.

    Storage:

        O(n + L + m + R)

    No complete exponential assignment table is built.

    Optional weighting increases the selection weight of
    clauses that remain violated at the end of a restart.
    Weighting changes the proposal distribution, not
    the underlying verification semantics.
    """

    def __init__(
        self,
        seed=0,
        max_restarts=40,
        steps_per_restart=4000,
        weighting=False
    ):

        if (
            type(max_restarts) is not int
            or max_restarts < 1
        ):
            raise ValueError(
                "max_restarts must be a positive integer"
            )

        if (
            type(steps_per_restart) is not int
            or steps_per_restart < 0
        ):
            raise ValueError(
                "steps_per_restart must be "
                "a nonnegative integer"
            )

        if type(weighting) is not bool:
            raise ValueError(
                "weighting must be a boolean"
            )

        self.rng = random.Random(seed)
        self.max_restarts = max_restarts
        self.steps_per_restart = steps_per_restart
        self.weighting = weighting

    @staticmethod
    def _build_delta(n_vars, clauses):

        occurrences = [
            set() for _ in range(n_vars + 1)
        ]

        for idx, clause in enumerate(clauses):

            for lit in clause:
                occurrences[abs(lit)].add(idx)

        return [
            tuple(sorted(indices))
            for indices in occurrences
        ]

    def solve(self, clauses, n_vars):

        clauses = normalize_cnf(
            clauses,
            n_vars
        )

        if not clauses:

            return (
                "SAT",
                {
                    v: True
                    for v in range(1, n_vars + 1)
                },
                0,
                {
                    "restarts": 0,
                    "steps": 0,
                    "residual_energies": [],
                    "min_residual": 0
                }
            )

        if any(not c for c in clauses):

            model = {
                v: True
                for v in range(1, n_vars + 1)
            }

            energy = violation_energy(
                clauses,
                model
            )

            return (
                "UNKNOWN",
                model,
                energy,
                {
                    "restarts": 0,
                    "steps": 0,
                    "residual_energies": [],
                    "min_residual": energy,
                    "reason": "explicit empty clause"
                }
            )

        occurrences = self._build_delta(
            n_vars,
            clauses
        )

        # Ordered literals ensure reproducibility.

        choices = [
            tuple(sorted(c))
            for c in clauses
        ]

        weights = (
            [1.0] * len(clauses)
            if self.weighting
            else None
        )

        best_e = math.inf
        best_a = None

        hist = []
        total_steps = 0

        beta0 = 0.3
        beta1 = 4.0

        def sat_result(assignment, restart):

            if not verify_model(
                clauses,
                n_vars,
                assignment
            ):
                raise RuntimeError(
                    "zero-energy model failed verification"
                )

            return (
                "SAT",
                dict(assignment),
                0,
                {
                    "restarts": restart,
                    "steps": total_steps,
                    "residual_energies": hist + [0],
                    "min_residual": 0
                }
            )

        for restart in range(
            1,
            self.max_restarts + 1
        ):

            # Independent random quench.

            assignment = {
                v: self.rng.random() < 0.5
                for v in range(1, n_vars + 1)
            }

            # Indexed set for constant-time insertion,
            # deletion and unweighted random selection.

            violated = [
                i
                for i, c in enumerate(clauses)
                if not clause_satisfied(c, assignment)
            ]

            position = {
                idx: pos
                for pos, idx in enumerate(violated)
            }

            def add_violation(idx):

                if idx not in position:

                    position[idx] = len(violated)
                    violated.append(idx)

            def remove_violation(idx):

                pos = position.pop(idx)
                last = violated.pop()

                if pos < len(violated):

                    violated[pos] = last
                    position[last] = pos

            if len(violated) < best_e:

                best_e = len(violated)
                best_a = dict(assignment)

            if not violated:

                return sat_result(
                    assignment,
                    restart
                )

            for step in range(
                self.steps_per_restart
            ):

                total_steps += 1

                # Spectral temperature schedule.

                t = step / max(
                    1,
                    self.steps_per_restart - 1
                )

                beta = beta0 * (
                    beta1 / beta0
                ) ** t

                # Clause-directed proposal.

                if weights is None:

                    c_idx = self.rng.choice(
                        violated
                    )

                else:

                    c_idx = self.rng.choices(
                        violated,
                        weights=[
                            weights[i]
                            for i in violated
                        ],
                        k=1
                    )[0]

                v = abs(
                    self.rng.choice(
                        choices[c_idx]
                    )
                )

                newly_violated = []
                newly_satisfied = []

                assignment[v] = not assignment[v]

                # Evaluate only affected clauses.

                for idx in occurrences[v]:

                    before = idx not in position

                    after = clause_satisfied(
                        clauses[idx],
                        assignment
                    )

                    if before and not after:

                        newly_violated.append(idx)

                    elif not before and after:

                        newly_satisfied.append(idx)

                delta = (
                    len(newly_violated)
                    - len(newly_satisfied)
                )

                # Annealing-inspired acceptance.

                if (
                    delta <= 0
                    or self.rng.random()
                    < math.exp(-beta * delta)
                ):

                    for idx in newly_violated:

                        add_violation(idx)

                    for idx in newly_satisfied:

                        remove_violation(idx)

                    if len(violated) < best_e:

                        best_e = len(violated)
                        best_a = dict(assignment)

                    # Verify zero energy immediately,
                    # including the final permitted flip.

                    if not violated:

                        return sat_result(
                            assignment,
                            restart
                        )

                else:

                    assignment[v] = not assignment[v]

            hist.append(len(violated))

            # Persistent residual-energy weighting.

            if weights is not None:

                for idx in violated:

                    weights[idx] += 1.0

        if violation_energy(
            clauses,
            best_a
        ) != best_e:

            raise RuntimeError(
                "internal residual energy mismatch"
            )

        return (
            "UNKNOWN",
            best_a,
            best_e,
            {
                "restarts": self.max_restarts,
                "steps": total_steps,
                "residual_energies": hist,
                "min_residual": best_e,
                "reason": "relaxation budget exhausted"
            }
        )


# =============================================================================
# 3. Independent complete DPLL reference solver
# =============================================================================

def dpll_solve(clauses, n_vars):
    """
    Complete independent reference solver.

    Returns a verified complete model or None.

    Uses iterative depth-first search and unit
    propagation to avoid Python's recursion limit.

    Worst-case runtime remains exponential.
    """

    original = normalize_cnf(
        clauses,
        n_vars
    )

    # Remove tautological clauses.

    initial = [
        c for c in original
        if not any(-lit in c for lit in c)
    ]

    def simplify(cl, lit):

        return [
            c - {-lit}
            for c in cl
            if lit not in c
        ]

    stack = [
        (initial, {})
    ]

    while stack:

        cl, assn = stack.pop()

        # Unit propagation.

        while cl and not any(not c for c in cl):

            unit = next(
                (
                    next(iter(c))
                    for c in cl
                    if len(c) == 1
                ),
                None
            )

            if unit is None:

                break

            v = abs(unit)
            val = unit > 0

            if v in assn and assn[v] != val:

                cl = [set()]
                break

            assn[v] = val

            cl = simplify(
                cl,
                unit
            )

        if any(not c for c in cl):

            continue

        if not cl:

            model = {
                v: assn.get(v, True)
                for v in range(1, n_vars + 1)
            }

            if not verify_model(
                original,
                n_vars,
                model
            ):
                raise RuntimeError(
                    "DPLL returned an invalid model"
                )

            return model

        # Branch on a literal in a shortest clause.

        lit = min(
            min(cl, key=len),
            key=lambda x: (abs(x), x)
        )

        for choice in (-lit, lit):

            child = dict(assn)

            child[abs(choice)] = choice > 0

            stack.append(
                (
                    simplify(cl, choice),
                    child
                )
            )

    return None


# =============================================================================
# 4. Random 3-SAT generation
# =============================================================================

def random_3sat(n, m, seed=None):
    """
    Generate random 3-SAT near the hardness
    phase transition, commonly sampled at m/n ~ 4.26.
    """

    if (
        type(n) is not int
        or n < 3
        or type(m) is not int
        or m < 0
    ):
        raise ValueError(
            "random 3-SAT requires n >= 3 and m >= 0"
        )

    rng = random.Random(seed)

    clauses = []

    for _ in range(m):

        vs = rng.sample(
            range(1, n + 1),
            3
        )

        clauses.append(
            {
                v if rng.random() < 0.5 else -v
                for v in vs
            }
        )

    return n, clauses


# =============================================================================
# 5. Benchmark harness
# =============================================================================

def benchmark(
    n_list=(10, 15, 20, 25, 30),
    ratio=4.26,
    trials=5,
    seed=1234,
    restarts=40,
    steps=4000,
    weighting=False
):
    """
    Compare fixed-budget spectral relaxation against
    independent complete ground truth.

    UNKNOWN is treated as an UNSAT guess exclusively
    for binary heuristic scoring.

    Verified SAT coverage and missed SAT instances
    are reported separately.
    """

    if (
        trials < 1
        or not math.isfinite(ratio)
        or ratio < 0
    ):
        raise ValueError(
            "trials must be positive and ratio "
            "finite and nonnegative"
        )

    rng = random.Random(seed)

    results = []

    for n in n_list:

        m = int(ratio * n)

        tp = 0
        tn = 0
        fn = 0
        fp = 0

        t_spec = 0.0
        t_dpll = 0.0

        unknown_residuals = []

        for _ in range(trials):

            inst_seed = rng.randrange(10 ** 9)

            _, clauses = random_3sat(
                n,
                m,
                inst_seed
            )

            t0 = time.perf_counter()

            verdict, model, energy, _ = (
                SpectralRelaxationSolver(
                    inst_seed,
                    restarts,
                    steps,
                    weighting
                ).solve(
                    clauses,
                    n
                )
            )

            t_spec += time.perf_counter() - t0

            t0 = time.perf_counter()

            truth, _, backend = ground_truth(
                clauses,
                n
            )

            t_dpll += time.perf_counter() - t0

            if verdict == "SAT":

                if not verify_model(
                    clauses,
                    n,
                    model
                ):
                    raise RuntimeError(
                        "invalid relaxation model"
                    )

                if truth:

                    tp += 1

                else:

                    fp += 1

            else:

                unknown_residuals.append(
                    energy
                )

                if truth:

                    fn += 1

                else:

                    tn += 1

        results.append(
            {
                "n": n,
                "m": m,
                "trials": trials,
                "weighting": weighting,
                "backend": backend,
                "accuracy": (tp + tn) / trials,
                "spectral_s": t_spec / trials,
                "dpll_s": t_dpll / trials,
                "sat_frac": (tp + fn) / trials,
                "verified_sat": tp,
                "unknown_sat": fn,
                "unknown_unsat": tn,
                "false_sat": fp,
                "unknown": fn + tn,
                "sat_recall": (
                    tp / (tp + fn)
                    if tp + fn
                    else None
                ),
                "mean_unknown_energy": (
                    sum(unknown_residuals)
                    / len(unknown_residuals)
                    if unknown_residuals
                    else None
                )
            }
        )

    return results


# =============================================================================
# 6. Structured mathematical instance generators
# =============================================================================

def graph_coloring_cnf(
    vertices,
    edges,
    colors
):
    """
    Encode graph coloring as CNF.

    Every vertex receives exactly one color.
    Adjacent vertices must receive different colors.
    """

    if type(colors) is not int or colors < 1:

        raise ValueError(
            "colors must be a positive integer"
        )

    vertices = list(vertices)
    edges = list(edges)

    if len(set(vertices)) != len(vertices):

        raise ValueError(
            "vertices must be distinct"
        )

    index = {
        v: i
        for i, v in enumerate(vertices)
    }

    if any(
        u not in index or w not in index
        for u, w in edges
    ):
        raise ValueError(
            "edge references unknown vertex"
        )

    def x(v, c):

        return index[v] * colors + c + 1

    clauses = []

    for v in vertices:

        # At least one color.

        clauses.append(
            {
                x(v, c)
                for c in range(colors)
            }
        )

        # At most one color.

        clauses.extend(
            {
                -x(v, c1),
                -x(v, c2)
            }
            for c1, c2 in itertools.combinations(
                range(colors),
                2
            )
        )

    # Adjacent vertices cannot share a color.

    clauses.extend(
        {
            -x(u, c),
            -x(w, c)
        }
        for u, w in edges
        for c in range(colors)
    )

    return (
        len(vertices) * colors,
        clauses
    )


def _xor3(a, b, c, want):

    patterns = {
        True: (
            (1, 1, 1),
            (1, -1, -1),
            (-1, 1, -1),
            (-1, -1, 1)
        ),
        False: (
            (-1, 1, 1),
            (1, -1, 1),
            (1, 1, -1),
            (-1, -1, -1)
        )
    }

    return [
        {
            s * v
            for s, v in zip(
                neg,
                (a, b, c)
            )
        }
        for neg in patterns[want]
    ]


def parity_cnf(
    n,
    constraints,
    seed=None
):
    """
    Generate random ternary parity constraints
    over the binary field GF(2).

    Each parity constraint is represented by
    four clauses excluding the forbidden assignments.
    """

    if (
        type(n) is not int
        or n < 3
        or type(constraints) is not int
        or constraints < 0
    ):
        raise ValueError(
            "parity requires n >= 3 "
            "and constraints >= 0"
        )

    rng = random.Random(seed)

    clauses = []

    for _ in range(constraints):

        a, b, c = rng.sample(
            range(1, n + 1),
            3
        )

        clauses.extend(
            _xor3(
                a,
                b,
                c,
                rng.random() < 0.5
            )
        )

    return n, clauses


def pigeonhole_cnf(
    pigeons,
    holes
):
    """
    Encode the pigeonhole principle.

    SAT if and only if pigeons <= holes.

    Every pigeon occupies at least one hole.
    No two pigeons may occupy the same hole.
    """

    if (
        type(pigeons) is not int
        or type(holes) is not int
        or min(pigeons, holes) < 1
    ):
        raise ValueError(
            "pigeons and holes must be "
            "positive integers"
        )

    def p(i, j):

        return (i - 1) * holes + j

    clauses = [
        {
            p(i, j)
            for j in range(1, holes + 1)
        }
        for i in range(1, pigeons + 1)
    ]

    clauses.extend(
        {
            -p(i, j),
            -p(k, j)
        }
        for j in range(1, holes + 1)
        for i, k in itertools.combinations(
            range(1, pigeons + 1),
            2
        )
    )

    return (
        pigeons * holes,
        clauses
    )


# =============================================================================
# 7. Optional complete ground-truth backend
# =============================================================================

def ground_truth(
    clauses,
    n_vars
):
    """
    Independent complete SAT decision.

    Returns:

        is_sat
        model_or_None
        backend_name

    Uses optional PySAT/CaDiCaL when available.
    Otherwise uses the standard-library DPLL solver.
    """

    normalized = normalize_cnf(
        clauses,
        n_vars
    )

    try:

        from pysat.solvers import Cadical153

    except ImportError:

        model = dpll_solve(
            normalized,
            n_vars
        )

        return (
            model is not None,
            model,
            "dpll"
        )

    with Cadical153(
        bootstrap_with=[
            sorted(c)
            for c in normalized
        ]
    ) as solver:

        if not solver.solve():

            return (
                False,
                None,
                "pysat-cadical153"
            )

        model = {
            abs(l): l > 0
            for l in (solver.get_model() or [])
            if 1 <= abs(l) <= n_vars
        }

        for v in range(1, n_vars + 1):

            model.setdefault(v, True)

        if not verify_model(
            normalized,
            n_vars,
            model
        ):
            raise RuntimeError(
                "invalid PySAT model"
            )

        return (
            True,
            model,
            "pysat-cadical153"
        )


# =============================================================================
# 8. Residual-energy calibration
# =============================================================================

def _signature(
    sat_vals,
    unsat_vals
):
    """
    Descriptive threshold and rank-based separation.

    AUC = probability that a random UNSAT feature
    exceeds a random missed-SAT feature, with
    half credit for ties.

    AUC 0.5 indicates no directional rank signal.
    AUC 1.0 indicates perfect rank separation
    on the observed sample.

    These are descriptive statistics, not proofs.
    """

    if not sat_vals or not unsat_vals:

        return None

    values = sorted(
        set(sat_vals + unsat_vals)
    )

    # Include both constant classifiers.

    candidates = values + [
        math.nextafter(
            values[-1],
            math.inf
        )
    ]

    def score(cut):

        return (
            sum(v < cut for v in sat_vals)
            + sum(v >= cut for v in unsat_vals)
        ) / (
            len(sat_vals)
            + len(unsat_vals)
        )

    cut = max(
        candidates,
        key=score
    )

    auc = sum(
        (u > s) + 0.5 * (u == s)
        for u in unsat_vals
        for s in sat_vals
    ) / (
        len(sat_vals)
        * len(unsat_vals)
    )

    return {
        "threshold": cut,
        "accuracy": score(cut),
        "auc": auc
    }


def calibrate(
    n,
    ratio=4.26,
    trials=20,
    seed=1234,
    restarts=10,
    steps=1000,
    weighting=False
):
    """
    Investigate statistical signatures of residual
    violation energy.

    Verified SAT instances are excluded from the
    signature comparison because their minimum
    residual energy is trivially zero.

    The comparison instead considers:

        SAT instances missed by relaxation
        UNSAT instances unresolved by relaxation

    Thresholds are fitted and evaluated on the same
    sample. They are descriptive, not independently
    validated classification guarantees.
    """

    if (
        trials < 1
        or not math.isfinite(ratio)
        or ratio < 0
    ):
        raise ValueError(
            "trials must be positive and ratio "
            "finite and nonnegative"
        )

    rng = random.Random(seed)

    m = int(ratio * n)

    solved = []
    missed_sat = []
    unsat = []

    for _ in range(trials):

        inst_seed = rng.randrange(10 ** 9)

        _, clauses = random_3sat(
            n,
            m,
            inst_seed
        )

        truth, _, _ = ground_truth(
            clauses,
            n
        )

        verdict, model, energy, stats = (
            SpectralRelaxationSolver(
                inst_seed,
                restarts,
                steps,
                weighting
            ).solve(
                clauses,
                n
            )
        )

        hist = stats["residual_energies"]

        entry = {
            "min_residual": energy,
            "mean_residual": (
                sum(hist) / len(hist)
                if hist
                else None
            ),
            "residuals": hist
        }

        if verdict == "SAT":

            solved.append(entry)

        elif truth:

            missed_sat.append(entry)

        else:

            unsat.append(entry)

    def class_stats(entries):

        if not entries:

            return {
                "count": 0
            }

        mins = [
            e["min_residual"]
            for e in entries
        ]

        means = [
            e["mean_residual"]
            for e in entries
        ]

        return {
            "count": len(entries),
            "min_residual_mean": (
                sum(mins) / len(mins)
            ),
            "min_residual_min": min(mins),
            "min_residual_max": max(mins),
            "mean_residual_mean": (
                sum(means) / len(means)
            ),
            "frac_restart_at_best": (
                sum(
                    e["residuals"].count(
                        e["min_residual"]
                    )
                    for e in entries
                )
                / sum(
                    len(e["residuals"])
                    for e in entries
                )
            )
        }

    signatures = {}

    for key in (
        "min_residual",
        "mean_residual"
    ):

        sig = _signature(
            [
                e[key]
                for e in missed_sat
            ],
            [
                e[key]
                for e in unsat
            ]
        )

        if sig is not None:

            signatures[key] = sig

    return {
        "n": n,
        "m": m,
        "trials": trials,
        "restarts": restarts,
        "steps": steps,
        "weighting": weighting,
        "solved_sat": len(solved),
        "missed_sat": len(missed_sat),
        "unsat": len(unsat),
        "sat_class": class_stats(missed_sat),
        "unsat_class": class_stats(unsat),
        "signatures": signatures,
        "threshold": signatures.get(
            "min_residual",
            {}
        ).get("threshold"),
        "threshold_accuracy": signatures.get(
            "min_residual",
            {}
        ).get("accuracy"),
        "auc": signatures.get(
            "min_residual",
            {}
        ).get("auc")
    }


# =============================================================================
# 9. Independent validation infrastructure
# =============================================================================

def _require(
    condition,
    message
):

    if not condition:

        raise AssertionError(message)


def _brute_force(
    clauses,
    n
):
    """
    Independent small-instance testing oracle.

    Never used by the spectral relaxation solver.
    """

    for bits in itertools.product(
        (False, True),
        repeat=n
    ):

        a = dict(
            enumerate(bits, 1)
        )

        if all(
            any(
                bits[abs(lit) - 1] == (lit > 0)
                for lit in c
            )
            for c in clauses
        ):
            return a

    return None


def selftest():

    print(
        "=== Spectral Device 1.0 "
        "| Extension I: Spectral SAT ==="
    )

    # -------------------------------------------------------------------------
    # T1: Parser correctness
    # -------------------------------------------------------------------------

    _require(
        parse_dimacs(
            "c test\np cnf 3 3\n"
            "1 -2\n3 0 2 0\n0\n"
        )
        == (
            3,
            [
                {1, -2, 3},
                {2},
                set()
            ]
        ),
        "multiline/empty clause parser"
    )

    _require(
        parse_dimacs(
            "p cnf 0 0\n"
        ) == (0, []),
        "empty formula parser"
    )

    _require(
        parse_dimacs(
            "1 0\n-2 0\n%\n0\n"
        )
        == (
            2,
            [
                {1},
                {-2}
            ]
        ),
        "headerless parser"
    )

    malformed = (
        "p cnf 1 1\n2 0",
        "p cnf 1 2\n1 0",
        "p cnf 1 1\n1",
        "p cnf -1 0",
        "p cnf 1 1\nx 0",
        "p cnf 1 0\np cnf 1 0"
    )

    for bad in malformed:

        try:

            parse_dimacs(bad)

        except ValueError:

            pass

        else:

            raise AssertionError(
                f"invalid DIMACS accepted: {bad!r}"
            )

    print(
        "PASS T1: DIMACS parser and "
        "malformed-input rejection"
    )

    # -------------------------------------------------------------------------
    # T2: Hand-checkable mathematical cases
    # -------------------------------------------------------------------------

    hand = [
        (0, [], True),
        (0, [set()], False),
        (3, [], True),
        (1, [{1}, {-1}], False),
        (1, [{1, -1}], True),
        (
            3,
            [
                {1},
                {-1, 2},
                {-2, 3}
            ],
            True
        ),
        (
            2,
            [
                {1, 2},
                {-1, 2},
                {1, -2},
                {-1, -2}
            ],
            False
        )
    ]

    for n, cl, expected in hand:

        model = dpll_solve(
            cl,
            n
        )

        _require(
            (model is not None) == expected,
            "DPLL hand-case verdict"
        )

        v, a, e, stats = (
            SpectralRelaxationSolver(
                1,
                3,
                100
            ).solve(
                cl,
                n
            )
        )

        _require(
            e == violation_energy(cl, a),
            "relaxation energy mismatch"
        )

        _require(
            stats["min_residual"] == e,
            "residual statistic mismatch"
        )

        _require(
            v == (
                "SAT"
                if expected
                else "UNKNOWN"
            ),
            "relaxation hand-case verdict"
        )

        if v == "SAT":

            _require(
                verify_model(cl, n, a),
                "invalid SAT model"
            )

    print(
        "PASS T2: Seven mathematical hand cases"
    )

    # -------------------------------------------------------------------------
    # T3: Final-step detection
    # -------------------------------------------------------------------------

    v, a, e, stats = (
        SpectralRelaxationSolver(
            0,
            1,
            1
        ).solve(
            [{1}],
            1
        )
    )

    _require(
        v == "SAT"
        and a == {1: True}
        and e == 0
        and stats["steps"] == 1,
        "final-step SAT not recognized"
    )

    v, a, e, _ = (
        SpectralRelaxationSolver(
            0,
            1,
            0
        ).solve(
            [{1}],
            1
        )
    )

    _require(
        v == "UNKNOWN" and e == 1,
        "zero budget must remain UNKNOWN"
    )

    print(
        "PASS T3: Final-step SAT and "
        "zero-budget UNKNOWN"
    )

    # -------------------------------------------------------------------------
    # T4: Exhaustive two-variable CNF validation
    # -------------------------------------------------------------------------

    universe = [
        {
            l
            for l, sign in zip(
                (1, 2),
                signs
            )
            if sign == 1
        }
        |
        {
            -l
            for l, sign in zip(
                (1, 2),
                signs
            )
            if sign == -1
        }
        for signs in itertools.product(
            (-1, 0, 1),
            repeat=2
        )
    ]

    for mask in range(
        1 << len(universe)
    ):

        cl = [
            c
            for i, c in enumerate(universe)
            if mask & (1 << i)
        ]

        truth = _brute_force(cl, 2)
        exact = dpll_solve(cl, 2)

        _require(
            (truth is None) == (exact is None),
            f"DPLL exhaustive case {mask}"
        )

        v, a, e, _ = (
            SpectralRelaxationSolver(
                mask,
                2,
                12
            ).solve(
                cl,
                2
            )
        )

        _require(
            e == violation_energy(cl, a),
            f"energy case {mask}"
        )

        if v == "SAT":

            _require(
                truth is not None
                and verify_model(cl, 2, a),
                f"false SAT case {mask}"
            )

        else:

            _require(
                v == "UNKNOWN" and e > 0,
                f"invalid UNKNOWN case {mask}"
            )

    print(
        "PASS T4: 512 exhaustive "
        "two-variable CNF comparisons"
    )

    # -------------------------------------------------------------------------
    # T5: Randomized independent validation
    # -------------------------------------------------------------------------

    rng = random.Random(20261128)

    for i in range(300):

        n = rng.randint(1, 8)

        literals = (
            list(range(1, n + 1))
            + list(range(-n, 0))
        )

        cl = [
            set(
                rng.sample(
                    literals,
                    rng.randint(
                        1,
                        min(5, 2 * n)
                    )
                )
            )
            for _ in range(
                rng.randint(0, 24)
            )
        ]

        truth = _brute_force(cl, n)

        exact = dpll_solve(cl, n)

        _require(
            (truth is None) == (exact is None),
            f"random DPLL case {i}"
        )

        v, a, e, s = (
            SpectralRelaxationSolver(
                i,
                3,
                100
            ).solve(
                cl,
                n
            )
        )

        _require(
            e == violation_energy(cl, a)
            == s["min_residual"],
            f"random energy case {i}"
        )

        _require(
            v != "SAT"
            or (
                truth is not None
                and verify_model(cl, n, a)
            ),
            f"random false SAT case {i}"
        )

    print(
        "PASS T5: 300 randomized CNF comparisons "
        "against brute force"
    )

    # -------------------------------------------------------------------------
    # T6: Reproducibility
    # -------------------------------------------------------------------------

    _, cl = random_3sat(
        10,
        42,
        42
    )

    a = SpectralRelaxationSolver(
        42,
        3,
        100
    ).solve(cl, 10)

    b = SpectralRelaxationSolver(
        42,
        3,
        100
    ).solve(cl, 10)

    _require(
        a == b,
        "fixed-seed results differ"
    )

    print(
        "PASS T6: Deterministic "
        "fixed-seed relaxation"
    )

    # -------------------------------------------------------------------------
    # T7: Structured mathematical validation
    # -------------------------------------------------------------------------

    edges = [
        (i, (i + 1) % 5)
        for i in range(5)
    ]

    nc, c5 = graph_coloring_cnf(
        range(5),
        iter(edges),
        3
    )

    _require(
        len(c5) == 35,
        "generator edges lost"
    )

    nk, k4 = graph_coloring_cnf(
        range(4),
        itertools.combinations(
            range(4),
            2
        ),
        3
    )

    _require(
        not ground_truth(k4, nk)[0],
        "K4 must be UNSAT"
    )

    _require(
        ground_truth(c5, nc)[0],
        "C5 must be SAT"
    )

    _require(
        SpectralRelaxationSolver(
            7,
            10,
            3000
        ).solve(c5, nc)[0] == "SAT",
        "C5 relaxation"
    )

    np_, php44 = pigeonhole_cnf(
        4,
        4
    )

    nq, php54 = pigeonhole_cnf(
        5,
        4
    )

    _require(
        ground_truth(php44, np_)[0],
        "PHP(4,4) must be SAT"
    )

    _require(
        not ground_truth(php54, nq)[0],
        "PHP(5,4) must be UNSAT"
    )

    npar, par = parity_cnf(
        6,
        5,
        seed=3
    )

    _require(
        ground_truth(par, npar)[0]
        == (_brute_force(par, npar) is not None),
        "parity truth"
    )

    # Verify every ternary XOR pattern.

    for rhs in (False, True):

        for bits in itertools.product(
            (False, True),
            repeat=3
        ):

            model = dict(
                enumerate(bits, 1)
            )

            _require(
                (
                    violation_energy(
                        _xor3(1, 2, 3, rhs),
                        model
                    ) == 0
                )
                == (
                    (sum(bits) % 2) == rhs
                ),
                "XOR encoding"
            )

    print(
        "PASS T7: Structured instances "
        "and exhaustive ternary XOR encoding"
    )

    # -------------------------------------------------------------------------
    # T8: Adaptive weighting
    # -------------------------------------------------------------------------

    aw = SpectralRelaxationSolver(
        42,
        5,
        200,
        weighting=True
    ).solve(cl, 10)

    bw = SpectralRelaxationSolver(
        42,
        5,
        200,
        weighting=True
    ).solve(cl, 10)

    _require(
        aw == bw,
        "weighted reproducibility"
    )

    for n, formula in (
        (nc, c5),
        (nq, php54)
    ):

        v, a, e, _ = (
            SpectralRelaxationSolver(
                7,
                10,
                1000,
                weighting=True
            ).solve(
                formula,
                n
            )
        )

        _require(
            e == violation_energy(
                formula,
                a
            ),
            "weighted energy"
        )

        _require(
            v != "SAT"
            or verify_model(
                formula,
                n,
                a
            ),
            "weighted model"
        )

        if n == nq:

            _require(
                v == "UNKNOWN" and e > 0,
                "weighted UNSAT must remain UNKNOWN"
            )

    print(
        "PASS T8: Adaptive clause weighting "
        "and semantic preservation"
    )

    # -------------------------------------------------------------------------
    # T9: Residual-energy calibration
    # -------------------------------------------------------------------------

    _require(
        _signature(
            [1, 1],
            [1]
        )["accuracy"] == 2 / 3,
        "threshold must include all-SAT choice"
    )

    _require(
        _signature(
            [1],
            [1]
        )["auc"] == 0.5,
        "AUC tie"
    )

    print(
        "PASS T9: Calibration thresholds "
        "and AUC ties"
    )

    print(
        "--- self-test: 9/9 PASS ---"
    )

    return True


# =============================================================================
# 10. Structured experimental suite
# =============================================================================

def _run_structured(args):

    cases = [
        (
            "C5 3-coloring",
            *graph_coloring_cnf(
                range(5),
                [
                    (i, (i + 1) % 5)
                    for i in range(5)
                ],
                3
            )
        ),
        (
            "K4 3-coloring",
            *graph_coloring_cnf(
                range(4),
                itertools.combinations(
                    range(4),
                    2
                ),
                3
            )
        ),
        (
            "parity 24/16",
            *parity_cnf(
                24,
                16,
                9
            )
        ),
        (
            "PHP(4,4)",
            *pigeonhole_cnf(4, 4)
        ),
        (
            "PHP(5,4)",
            *pigeonhole_cnf(5, 4)
        )
    ]

    print(
        "UNKNOWN is not UNSAT. "
        "Ground truth determines the exact verdict."
    )

    for name, n, clauses in cases:

        t = time.perf_counter()

        v, a, e, stats = (
            SpectralRelaxationSolver(
                args.seed,
                args.restarts,
                args.steps,
                args.weighting
            ).solve(
                clauses,
                n
            )
        )

        elapsed = (
            time.perf_counter() - t
        )

        truth, _, backend = ground_truth(
            clauses,
            n
        )

        print(
            f"{name}: "
            f"relaxation={v} E={e}; "
            f"truth={'SAT' if truth else 'UNSAT'} "
            f"({backend}); "
            f"{elapsed:.4f}s"
        )


# =============================================================================
# 11. Residual-energy experimental report
# =============================================================================

def _run_calibrate(args):

    report = calibrate(
        args.n,
        args.ratio,
        args.trials,
        args.seed,
        args.restarts,
        args.steps,
        args.weighting
    )

    print(
        f"n={report['n']} "
        f"m={report['m']} "
        f"trials={report['trials']} "
        f"budget={report['restarts']}"
        f"x{report['steps']}"
    )

    print(
        f"solved_SAT={report['solved_sat']} "
        f"missed_SAT={report['missed_sat']} "
        f"UNSAT={report['unsat']}"
    )

    for key in (
        "sat_class",
        "unsat_class"
    ):

        print(
            key,
            report[key]
        )

    for key, sig in report[
        "signatures"
    ].items():

        print(
            f"{key}: "
            f"threshold={sig['threshold']:.6g} "
            f"in-sample_accuracy={sig['accuracy']:.1%} "
            f"AUC={sig['auc']:.3f}"
        )

    if not report["signatures"]:

        print(
            "Signature not measurable: "
            "one or both UNKNOWN classes empty."
        )

    print(
        "Descriptive calibration only; "
        "no held-out validation or UNSAT certificate."
    )


# =============================================================================
# 12. Benchmark and model presentation
# =============================================================================

def _print_benchmark(rows):

    print(
        "UNKNOWN is not UNSAT; "
        "guess accuracy treats UNKNOWN as "
        "UNSAT only for scoring."
    )

    for r in rows:

        recall = (
            "n/a"
            if r["sat_recall"] is None
            else f"{r['sat_recall']:.1%}"
        )

        print(
            f"n={r['n']:3d} "
            f"m={r['m']:4d} "
            f"trials={r['trials']:2d} "
            f"guess_acc={r['accuracy']:.1%} "
            f"SAT_recall={recall} "
            f"verified_SAT={r['verified_sat']} "
            f"UNKNOWN={r['unknown']} "
            f"missed_SAT={r['unknown_sat']} "
            f"false_SAT={r['false_sat']} "
            f"spectral={r['spectral_s']:.4f}s "
            f"reference={r['dpll_s']:.4f}s "
            f"({r['backend']})"
        )


def _print_model(model):

    print(
        "MODEL: "
        + " ".join(
            map(
                str,
                model_to_dimacs(model).values()
            )
        )
        + (" " if model else "")
        + "0"
    )


# =============================================================================
# 13. Command-line interface
# =============================================================================

def _cli(argv=None):

    p = argparse.ArgumentParser(
        description=(
            "Spectral Device 1.0 "
            "Extension I: Spectral SAT"
        )
    )

    sub = p.add_subparsers(
        dest="cmd"
    )

    # Self-test.

    sub.add_parser(
        "selftest",
        help="run reproducible correctness tests"
    )

    # Real-formula solver.

    solve = sub.add_parser(
        "solve",
        help="relax a DIMACS CNF formula"
    )

    solve.add_argument(
        "path",
        type=Path
    )

    solve.add_argument(
        "--seed",
        type=int,
        default=0
    )

    solve.add_argument(
        "--restarts",
        type=int,
        default=40
    )

    solve.add_argument(
        "--steps",
        type=int,
        default=4000
    )

    solve.add_argument(
        "--verify",
        action="store_true",
        help=(
            "also run complete DPLL "
            "(can be expensive)"
        )
    )

    # Benchmark.

    bench = sub.add_parser(
        "bench",
        help="compare relaxation against ground truth"
    )

    bench.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[10, 15, 20, 25, 30]
    )

    bench.add_argument(
        "--ratio",
        type=float,
        default=4.26
    )

    bench.add_argument(
        "--trials",
        type=int,
        default=5
    )

    bench.add_argument(
        "--seed",
        type=int,
        default=1234
    )

    bench.add_argument(
        "--restarts",
        type=int,
        default=40
    )

    bench.add_argument(
        "--steps",
        type=int,
        default=4000
    )

    bench.add_argument(
        "--quick",
        action="store_true",
        help=(
            "use sizes 8, 12, 16; "
            "3 trials; 5 restarts; 500 steps"
        )
    )

    # Structured mathematics.

    structured = sub.add_parser(
        "structured",
        help="run structured mathematical instances"
    )

    structured.add_argument(
        "--seed",
        type=int,
        default=7
    )

    structured.add_argument(
        "--restarts",
        type=int,
        default=40
    )

    structured.add_argument(
        "--steps",
        type=int,
        default=4000
    )

    # Residual-energy signature calibration.

    cal = sub.add_parser(
        "calibrate",
        help="investigate residual-energy signatures"
    )

    cal.add_argument(
        "--n",
        type=int,
        default=30
    )

    cal.add_argument(
        "--ratio",
        type=float,
        default=4.26
    )

    cal.add_argument(
        "--trials",
        type=int,
        default=20
    )

    cal.add_argument(
        "--seed",
        type=int,
        default=1234
    )

    cal.add_argument(
        "--restarts",
        type=int,
        default=10
    )

    cal.add_argument(
        "--steps",
        type=int,
        default=1000
    )

    for command in (
        solve,
        bench,
        structured,
        cal
    ):

        command.add_argument(
            "--weighting",
            action="store_true",
            help="enable adaptive clause weighting"
        )

    args = p.parse_args(argv)

    try:

        if args.cmd in (
            None,
            "selftest"
        ):

            selftest()

        elif args.cmd == "bench":

            sizes = args.sizes
            trials = args.trials
            restarts = args.restarts
            steps = args.steps

            if args.quick:

                sizes = [8, 12, 16]
                trials = 3
                restarts = 5
                steps = 500

            _print_benchmark(
                benchmark(
                    sizes,
                    args.ratio,
                    trials,
                    args.seed,
                    restarts,
                    steps,
                    args.weighting
                )
            )

        elif args.cmd == "structured":

            _run_structured(args)

        elif args.cmd == "calibrate":

            _run_calibrate(args)

        elif args.cmd == "solve":

            n, clauses = parse_dimacs(
                args.path.read_text(
                    encoding="utf-8"
                )
            )

            print(
                f"Loaded {len(clauses)} clauses "
                f"over {n} variables "
                f"from {args.path}"
            )

            verdict, model, e, stats = (
                SpectralRelaxationSolver(
                    args.seed,
                    args.restarts,
                    args.steps,
                    args.weighting
                ).solve(
                    clauses,
                    n
                )
            )

            print(
                f"RELAXATION: {verdict} "
                f"(best energy={e}, "
                f"steps={stats['steps']})"
            )

            if verdict == "SAT":

                _print_model(model)

            else:

                print(
                    "NOTE: relaxation gives "
                    "no UNSAT certificate."
                )

            if args.verify:

                exact = dpll_solve(
                    clauses,
                    n
                )

                truth = (
                    "SAT"
                    if exact is not None
                    else "UNSAT"
                )

                print(
                    f"DPLL: {truth}"
                )

                if (
                    verdict == "SAT"
                    and truth != "SAT"
                ):
                    raise RuntimeError(
                        "relaxation/DPLL disagreement"
                    )

                if (
                    verdict != "SAT"
                    and exact is not None
                ):

                    _print_model(exact)

    except (
        ValueError,
        OSError
    ) as exc:

        p.error(str(exc))

    return 0


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    raise SystemExit(_cli())


# =============================================================================
# END OF SPECTRAL DEVICE 1.0 | EXTENSION I: SPECTRAL SAT
#
# Computation through violation-energy relaxation.
# Verified solutions through independent mathematical checking.
# Residual energy as an experimental computational signature.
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
# Commercial licensing:
# CornfieldLabsllc@gmail.com
# =============================================================================
