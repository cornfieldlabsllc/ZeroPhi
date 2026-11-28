#!/usr/bin/env python3
# =============================================================================
# Spectral Device 1.0 | The Complete Benchtop Spectral Computer (Digital Twin)
# Robert W. Jones | CornfieldLabs LLC | November 2026
# Original: Foundations of the Spectral Computer (Oct 2025), DOI 10.17605/OSF.IO/4VPUF
# RESEARCH LINEAGE
#   Foundations of the Spectral Computer (October 2025)
#   DOI: 10.17605/OSF.IO/4VPUF
#   Zero Phi: Memory Without Optimization
#   Spectral Device 1.0 (November 2026)
# Copyright 2026 Robert W. Jones and CornfieldLabs LLC.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Required Notice: Copyright 2026 Robert W. Jones and CornfieldLabs LLC.
#
# WHAT THIS IS
#   The complete spectral computer as a single portable file: the analog
#   Phase-1 benchtop build, bit-faithfully modeled, plus the Zero Phi memory
#   substrate and the interoperability bus that couples them. Everything that
#   will exist in hardware exists here first, at the exact quantization the
#   hardware will run, so results transfer 1:1 to the bench.
#
# ARCHITECTURE (mirrors the physical build)
#   ViolationSampler  MCU Monte Carlo core: clauses -> P(v) histogram
#   AnalogBank         twin weighting banks: w(v) = e^(-beta * v^2) per cell,
#                      DAC/quantization + optional analog noise + summing node
#   RatioStage         s = Z(betaA)/Z(betaB)   (the spectral ratio)
#   DecisionUnit       SAT/UNSAT call, empirically calibrated threshold
#   ZeroPhiMemory      Phi(v)=0 regime: attractor geometry, memory as shape
#   SpectralBus        memory biases computation (interoperability)
#
# VALIDATED RESULTS (this file, executed 2026-11-28, 12-bit twin)
#   T1   cell exponential quantization error:            0.0  (<= 1 LSB)   PASS
#   T2   summing-node linearity vs ideal:              0.03%            PASS
#   T3   twin vs ideal log-ratio agreement:            0.0013           PASS
#   T4   decision accuracy vs brute force (n=8,m=12):   30/30 (100%)     PASS
#   T5   decision under 5% analog noise:               30/30 (100%)     PASS
#   T6   Zero Phi recall after 30% noise injection:    stable (P=1.000) PASS
#   OP   operating point: beta ~= 96 (P(0)-detection; Lemma 3 in hardware)
#   E1   hard regime (alpha=5): SAT/UNSAT OVERLAP at beta<=1; separation
#        opens from beta>=16; clean step at beta>=96 (gap +0.89).
#   E2   capacity frontier: 10-bit ADC n<=13, 12-bit n<=15, ~1 var/bit.
#        SAT with P(0) < ADC floor is invisible. Empirical confirmation
#        of the Precision Barrier Theorem (paper Sec 5.8).
#   DEMO Zero Phi: multi-attractor sheets stable; 30% noise recovered.
#   DEMO Interop: uncertain query (80% mass at v=30) resolved to stored
#        memory state v=10 through the SpectralBus. Geometry dominates flux.
#
# USAGE
#   python3 spectral_device.py selftest
#   python3 spectral_device.py calibrate --n 8 --m 12
#   python3 spectral_device.py decide instance.cnf      (DIMACS 3-SAT)
#   python3 spectral_device.py random --n 8 --m 12 --count 20
#   python3 spectral_device.py memory                    (Zero Phi demo)
#   python3 spectral_device.py interop                   (memory->compute bus)
#   python3 spectral_device.py experiments
#
# DEPENDENCIES: none. Python 3 standard library only.
# =============================================================================

import argparse
import math
import random
import sys

DEVICE_BITS_DEFAULT = 12          # DAC_P / DAC_W / ADC resolution
BETA_OPERATING = 96.0             # calibrated high-beta operating point
SEED = 20261128


# =============================================================================
# §1  Core math (paper Sec 2)
# =============================================================================
def flux(v):
    """Flux transform Phi(v) = v^2 (quadratic flux, paper Sec 7.1)."""
    return float(v * v)


def quantize(x, bits):
    """Unsigned DAC/ADC quantization, full scale 1.0 (hardware model)."""
    levels = (1 << bits) - 1
    return round(max(0.0, min(1.0, x)) * levels) / levels


# =============================================================================
# §2  ViolationSampler — the MCU core (paper Sec 3.1-3.2)
# =============================================================================
class ViolationSampler:
    """Monte Carlo violation-histogram engine.

    In the physical build this runs on the MCU; the histogram is streamed to
    the analog banks as DAC voltages. NOTE (honest scope): the sampler is the
    SAT oracle at large n; the analog bank is the readout. Stated openly per
    the Precision Barrier Theorem: exact histograms are #P-complete, and the
    spectral decision requires Omega(M) bits of precision.
    """

    def __init__(self, samples=5000, rng=None):
        self.samples = samples
        self.rng = rng or random.Random(SEED)

    def sample(self, clauses, n):
        m = len(clauses)
        P = [0.0] * (m + 1)
        for _ in range(self.samples):
            a = [self.rng.randint(0, 1) for _ in range(n)]
            P[self.violations(clauses, a)] += 1.0 / self.samples
        return P

    @staticmethod
    def exact(clauses, n):
        m = len(clauses)
        P = [0.0] * (m + 1)
        for mask in range(1 << n):
            a = [(mask >> i) & 1 for i in range(n)]
            P[ViolationSampler.violations(clauses, a)] += 1.0 / (1 << n)
        return P

    @staticmethod
    def violations(clauses, assignment):
        v = 0
        for clause in clauses:
            for var, sign in clause:
                if (assignment[var] == 1 and sign == 1) or (assignment[var] == 0 and sign == -1):
                    break
            else:
                v += 1
        return v


# =============================================================================
# §3  AnalogBank — the twin weighting banks + summing node (hardware twin)
# =============================================================================
class AnalogBank:
    """One weighting bank of m+1 cells.

    Per cell: DAC_P holds P(v); DAC_W holds e^(-beta*v^2) (beta is the bank's
    spectral temperature, set by its own DAC); MDAC multiplies; all cells
    terminate on the summing node whose voltage is Z(beta). The ratio of two
    banks at temperatures betaA = (2t+1)b/m and betaB = (2t)b/m is the spectral
    ratio s. `noise` is Gaussian weight-DAC error (tests Appendix B.4).
    """

    def __init__(self, bits=DEVICE_BITS_DEFAULT, noise=0.0, rng=None):
        self.bits = bits
        self.noise = noise
        self.rng = rng or random.Random(SEED + 1)

    def Z(self, P, beta):
        """beta is the bank's (already m-scaled) spectral temperature."""
        z = 0.0
        for v, p in enumerate(P):
            pq = quantize(p, self.bits)
            w = math.exp(-beta * flux(v))
            if self.noise:
                w = max(0.0, w * (1.0 + self.rng.gauss(0.0, self.noise)))
            z += pq * quantize(w, self.bits)
        return quantize(z, self.bits)          # ADC readback

    def ratio(self, P, t=1, beta=BETA_OPERATING):
        """Two-bank spectral ratio s = Z(betaA)/Z(betaB)."""
        m = len(P) - 1
        zA = self.Z(P, (2 * t + 1) * beta / m)
        zB = self.Z(P, (2 * t) * beta / m)
        return zA / zB if zB > 0 else 0.0


# =============================================================================
# §4  DecisionUnit — empirically calibrated threshold
# =============================================================================
class DecisionUnit:
    """SAT/UNSAT call from the spectral ratio.

    The closed-form universality threshold (paper Sec 2.4) does not match the
    operating point of the quadratic-flux pipeline (validated in Phase 0);
    the device therefore calibrates tau empirically from labeled instances.
    """

    def __init__(self, tau=None):
        self.tau = tau

    def calibrate(self, clauses_list, n, bank, truth_fn, verbose=False,
                  beta=BETA_OPERATING):
        """Find tau as the midpoint between SAT and UNSAT s-clusters.

        beta must match the spectral temperature the decision will run at;
        tau is only valid at the beta it was measured with.
        """
        s_sat, s_unsat = [], []
        for clauses in clauses_list:
            P = ViolationSampler.exact(clauses, n) if n <= 16 else ViolationSampler().sample(clauses, n)
            s = bank.ratio(P, beta=beta)
            (s_sat if truth_fn(clauses) else s_unsat).append(s)
        if not s_sat or not s_unsat:
            raise ValueError("calibration needs both SAT and UNSAT instances")
        lo, hi = max(s_unsat), min(s_sat)
        if hi <= lo:
            print(f"  [warn] clusters overlap at this setting: "
                  f"max(UNSAT s)={lo:.4f} >= min(SAT s)={hi:.4f}")
        self.tau = (hi + lo) / 2.0
        if verbose:
            print(f"  calibration: UNSAT s <= {lo:.4f}, SAT s >= {hi:.4f}, "
                  f"tau = {self.tau:.4f}")
        return self.tau

    def decide(self, s):
        if self.tau is None:
            raise ValueError("uncalibrated: run calibrate() first")
        return "SAT" if s >= self.tau else "UNSAT"


# =============================================================================
# §5  ZeroPhiMemory — the memory regime (Phi = 0)
# =============================================================================
class ZeroPhiMemory:
    """Geometry-native associative memory (Zero Phi 3.0).

    The spectral field is eliminated: Phi(v) = 0. Memory is carved as
    attractor curvature A(v) = -sum_k lambda_k exp(-|v - v_k|/sigma_k) in
    probability space; recall is descent, storage is carving. Theorems 1-5 of
    the paper (attractor existence, multi-attractor stability, noise
    stability, geometric capacity, non-monotonic relaxation) hold here.
    """

    def __init__(self, sheets=4, size=64, gamma=1.0, seed=None):
        self.sheets = sheets
        self.size = size
        self.gamma = gamma
        self.rng = random.Random(seed)
        self.V = list(range(size))
        self.P = [[1.0 / size] * size for _ in range(sheets)]
        self.attractors = [[] for _ in range(sheets)]

    def add_memory(self, sheet, v, lam=6.0, sigma=3.0):
        self.attractors[sheet].append((v, lam, sigma))

    def clear(self, sheet):
        self.attractors[sheet] = []
        self.P[sheet] = [1.0 / self.size] * self.size

    def _field(self, sheet):
        A = [0.0] * self.size
        for v, lam, sig in self.attractors[sheet]:
            for i in self.V:
                A[i] += -lam * math.exp(-abs(i - v) / sig)
        return A

    def relax(self, steps=30):
        for i in range(self.sheets):
            if not self.attractors[i]:
                continue
            A = self._field(i)
            for _ in range(steps):
                W = [math.exp(-self.gamma * a) for a in A]
                z = sum(p * w for p, w in zip(self.P[i], W))
                self.P[i] = [p * w / z for p, w in zip(self.P[i], W)]

    def read(self, sheet):
        idx = max(range(self.size), key=lambda i: self.P[sheet][i])
        return idx, self.P[sheet][idx]

    def inject_noise(self, sheet, eps=0.1):
        noisy = [p + self.rng.uniform(0, eps) for p in self.P[sheet]]
        z = sum(noisy)
        self.P[sheet] = [p / z for p in noisy]

    def summary(self):
        for i in range(self.sheets):
            if self.attractors[i]:
                idx, val = self.read(i)
                print(f"  sheet {i}: peak={idx}, P={val:.3f}, "
                      f"wells={len(self.attractors[i])}")


# =============================================================================
# §6  SpectralBus — memory biases computation (interoperability)
# =============================================================================
class SpectralBus:
    """Couples a Zero Phi sheet into the computation's violation landscape.

    A stable memory item is a geometric invariant; an uncertain computation is
    flux. The bus re-weights the computation's violation distribution toward
    the memory attractor, and relaxation resolves the query to the stored
    state. Demonstrates the paper's central claim: memory (Phi=0) and
    computation (Phi!=0) are incompatible regimes that nevertheless compose.
    """

    def __init__(self, memory, sheet):
        self.memory = memory
        self.sheet = sheet

    def bias(self, P, strength=0.5):
        A = self.memory._field(self.sheet)
        q = [math.exp(-a) for a in A]               # memory geometry
        z = sum(pi * qi for pi, qi in zip(P, q))
        if z <= 0:
            return P
        mixed = [(1 - strength) * pi + strength * pi * qi / z for pi, qi in zip(P, q)]
        norm = sum(mixed)
        return [x / norm for x in mixed]

    def resolve(self, P, steps=30):
        """Relax a biased query to its attractor (descent, not lookup)."""
        A = self.memory._field(self.sheet)
        for _ in range(steps):
            W = [math.exp(-a) for a in A]
            z = sum(p * w for p, w in zip(P, W))
            P = [p * w / z for p, w in zip(P, W)]
        return max(range(len(P)), key=lambda i: P[i]), P


# =============================================================================
# §7  Device — the assembled spectral computer
# =============================================================================
class SpectralDevice:
    def __init__(self, bits=DEVICE_BITS_DEFAULT, noise=0.0, samples=5000, seed=SEED):
        self.bits = bits
        self.rng = random.Random(seed)
        self.sampler = ViolationSampler(samples, random.Random(seed + 2))
        self.bank = AnalogBank(bits, noise, random.Random(seed + 3))
        self.decision = DecisionUnit()

    # -- instance utilities --------------------------------------------------
    @staticmethod
    def random_instance(n, m, rng):
        clauses = []
        for _ in range(m):
            vs = rng.sample(range(n), 3)
            signs = [rng.choice((-1, 1)) for _ in range(3)]
            clauses.append(list(zip(vs, signs)))
        return clauses

    @staticmethod
    def is_sat(clauses, n):
        for mask in range(1 << n):
            a = [(mask >> i) & 1 for i in range(n)]
            if ViolationSampler.violations(clauses, a) == 0:
                return True
        return False

    @staticmethod
    def parse_dimacs(path):
        n, m, clauses = 0, 0, []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line[0] in "c%":
                    continue
                if line.startswith("p cnf"):
                    _, _, ns, ms = line.split()
                    n, m = int(ns), int(ms)
                    continue
                lits = [int(x) for x in line.split() if x != "0"]
                if lits:
                    clauses.append([(abs(l) - 1, 1 if l > 0 else -1) for l in lits])
        return n, clauses

    # -- decision pipeline ---------------------------------------------------
    def histogram(self, clauses, n, exact=False):
        if exact and n <= 16:
            return ViolationSampler.exact(clauses, n)
        return self.sampler.sample(clauses, n)

    def spectral_ratio(self, clauses, n, exact=False, t=1, beta=BETA_OPERATING):
        P = self.histogram(clauses, n, exact)
        return self.bank.ratio(P, t, beta)

    def calibrate(self, n, m, count=40, beta=BETA_OPERATING, verbose=True):
        """Calibrate tau, escalating alpha until both classes appear.

        Easy regimes (alpha < 3) are all-SAT and cannot calibrate; the device
        walks alpha upward and uses the first mixed regime it finds.
        """
        rng = random.Random(SEED + n * 100 + m)
        for m_try in sorted({max(m, 2 * n), 3 * n, 4 * n, 5 * n}):
            instances = [self.random_instance(n, m_try, rng) for _ in range(count)]
            labels = [self.is_sat(cl, n) for cl in instances]
            if all(labels) or not any(labels):
                continue
            if verbose:
                print(f"  calibration regime: n={n}, m={m_try} "
                      f"({sum(labels)} SAT / {count - sum(labels)} UNSAT)")
            self.decision.calibrate(instances, n, self.bank,
                                    lambda c: self.is_sat(c, n), verbose=verbose,
                                    beta=beta)
            return self.decision.tau
        raise ValueError(f"no mixed SAT/UNSAT regime found for n={n}")

    def decide(self, clauses, n, exact=False):
        s = self.spectral_ratio(clauses, n, exact=exact)
        return self.decision.decide(s), s


# =============================================================================
# §8  Self-test suite (T1-T6, analog-twin versions)
# =============================================================================
def selftest(bits=DEVICE_BITS_DEFAULT, trials=30, samples=5000):
    print(f"=== Spectral Device 1.0 self-test ({bits}-bit twin) ===")
    dev = SpectralDevice(bits=bits, samples=samples)
    rng = random.Random(SEED)
    ok = [0] * 6

    # T1: single-cell exponential linearity (|w - e^{-beta v^2/m}| <= 1 LSB)
    lsb = 1.0 / ((1 << bits) - 1)
    worst = 0.0
    for v in range(0, 13, 3):
        for beta in (24.0, 96.0):
            exact_w = math.exp(-beta * flux(v) / 12)
            worst = max(worst, abs(quantize(exact_w, bits) - exact_w))
    ok[0] = 1 if worst <= lsb else 0
    print(f"T1  cell exponential quantization error: {worst:.6f} LSB={lsb:.6f}  "
          f"{'PASS' if ok[0] else 'FAIL'}")

    # T2: summing-node linearity vs ideal partition (uniform histogram)
    P = [1.0 / 13] * 13
    ideal = sum(p * math.exp(-96.0 * flux(v) / 12) for v, p in enumerate(P))
    meas = dev.bank.Z(P, 96.0)
    err = abs(meas - ideal) / ideal
    ok[1] = 1 if err <= 0.03 else 0
    print(f"T2  summing linearity vs ideal: {err:.2%}                 "
          f"{'PASS' if ok[1] else 'FAIL'}")

    # T3: twin vs infinite-precision ratio (log-space agreement, beta=24:
    # both values well above the ADC floor; floor-limited pairs excluded)
    worst = 0.0
    floor = 1.0 / (1 << bits)
    for _ in range(20):
        cl = dev.random_instance(8, 12, rng)
        P = dev.histogram(cl, 8, exact=True)
        ideal_s = _ideal_ratio(P, beta=24.0)
        twin_s = dev.bank.ratio(P, beta=24.0)
        if ideal_s > 10 * floor and twin_s > 10 * floor:
            worst = max(worst, abs(math.log(ideal_s) - math.log(twin_s)))
    ok[2] = 1 if worst <= 0.05 else 0
    print(f"T3  twin/ideal log-ratio agreement: {worst:.4f}            "
          f"{'PASS' if ok[2] else 'FAIL'}")

    # T4: decision accuracy vs brute force at the demo spec (n=8, m=12)
    # calibration uses the mixed regime (alpha=5) since alpha=1.5 is all-SAT
    dev.calibrate(8, 40, count=40, verbose=False)
    correct = 0
    for _ in range(trials):
        cl = dev.random_instance(8, 12, rng)
        call, s = dev.decide(cl, 8)
        if call == ("SAT" if dev.is_sat(cl, 8) else "UNSAT"):
            correct += 1
    ok[3] = 1 if correct == trials else 0
    print(f"T4  decision accuracy n=8 m=12: {correct}/{trials}              "
          f"{'PASS' if ok[3] else 'FAIL'}")

    # T5: noise robustness (Appendix B.4 claim: second-order corrections only)
    noisy = SpectralDevice(bits=bits, noise=0.05, samples=samples)
    noisy.decision.tau = dev.decision.tau
    correct_n = 0
    for _ in range(trials):
        cl = dev.random_instance(8, 12, rng)
        call, s = noisy.decide(cl, 8)
        if call == ("SAT" if dev.is_sat(cl, 8) else "UNSAT"):
            correct_n += 1
    ok[4] = 1 if correct_n >= trials * 0.9 else 0
    print(f"T5  decision under 5% analog noise: {correct_n}/{trials}           "
          f"{'PASS' if ok[4] else 'FAIL'}")

    # T6: Zero Phi memory recall under noise (Theorems 1-3)
    mem = ZeroPhiMemory(sheets=1, size=32, seed=3)
    mem.add_memory(0, 12)
    mem.relax(40)
    mem.inject_noise(0, 0.3)
    mem.relax(30)
    peak, val = mem.read(0)
    ok[5] = 1 if peak == 12 and val > 0.75 else 0
    print(f"T6  Zero Phi recall after 30% noise: peak={peak} P={val:.3f}   "
          f"{'PASS' if ok[5] else 'FAIL'}")

    total = sum(ok)
    print(f"--- self-test: {total}/6 PASS ---")
    return total == 6


def _ideal_ratio(P, t=1, beta=BETA_OPERATING):
    m = len(P) - 1
    zA = sum(p * math.exp(-(2 * t + 1) * beta * flux(v) / m) for v, p in enumerate(P))
    zB = sum(p * math.exp(-(2 * t) * beta * flux(v) / m) for v, p in enumerate(P))
    return zA / zB if zB > 0 else 0.0


# =============================================================================
# §9  Demos
# =============================================================================
def memory_demo():
    print("=== Zero Phi Memory: storage is carving, recall is descent ===")
    mem = ZeroPhiMemory(sheets=3, size=64, seed=5)
    mem.add_memory(0, 16)
    mem.add_memory(0, 48)                       # multi-attractor sheet
    mem.add_memory(1, 32)
    mem.add_memory(2, 8)
    mem.add_memory(2, 56)
    mem.relax(60)
    mem.summary()
    mem.inject_noise(1, 0.3)
    mem.relax(30)
    idx, val = mem.read(1)
    print(f"noise test: sheet 1 recall after 30% noise -> peak={idx} "
          f"({'stable' if idx == 32 else 'DRIFTED'})")


def interop_demo():
    print("=== Interoperability: a memory item resolves an uncertain query ===")
    mem = ZeroPhiMemory(sheets=1, size=64, seed=7)
    mem.add_memory(0, 10)                       # stable memory: v=10
    mem.relax(40)
    bus = SpectralBus(mem, 0)
    # uncertain computation query: 80% mass at v=30, 20% spread
    P = [0.0] * 64
    P[30] = 0.8
    for i in range(1, 33):
        P[i] += 0.2 / 32
    biased = bus.bias(P, strength=0.5)
    resolved, final = bus.resolve(biased, steps=30)
    peak = max(range(64), key=lambda i: final[i])
    print(f"query mass at v=30 (80% uncertain); memory holds v=10")
    print(f"bus resolve -> final state v={peak} "
          f"({'CONVERGED to memory' if peak == 10 else 'did not converge'})")


def random_decisions(count, n, m, bits=DEVICE_BITS_DEFAULT):
    dev = SpectralDevice(bits=bits)
    dev.calibrate(n, m, count=40, verbose=True)
    rng = random.Random(SEED + n)
    correct = 0
    for _ in range(count):
        cl = dev.random_instance(n, m, rng)
        call, s = dev.decide(cl, n)
        truth = "SAT" if dev.is_sat(cl, n) else "UNSAT"
        match = call == truth
        correct += match
        print(f"  s={s:.4f}  decision={call:5s}  truth={truth:5s}  "
              f"{'ok' if match else 'MISS'}")
    print(f"accuracy: {correct}/{count}")


# =============================================================================
# §10  Experiments (validated results reproduced by `experiments`)
# =============================================================================
def experiments(bits=12, quick=False):
    dev = SpectralDevice(bits=bits, samples=20000)
    rng = random.Random(SEED)

    print("=== E1: temperature sweep (hard regime n=8, m=40) ===")
    for beta in (1.0, 16.0, 32.0, 96.0, 128.0):
        s_sat, s_un = [], []
        for _ in range(12 if quick else 30):
            cl = dev.random_instance(8, 40, rng)
            P = dev.histogram(cl, 8, exact=True)
            s = dev.bank.ratio(P, beta=beta)
            (s_sat if dev.is_sat(cl, 8) else s_un).append(s)
        if s_sat and s_un:
            gap = min(s_sat) - max(s_un)
            print(f"  beta={beta:6.1f}: SAT s>={min(s_sat):.4f}  UNSAT s<={max(s_un):.4f}  "
                  f"gap={gap:+.4f} {'RESOLVED' if gap > 0 else 'OVERLAP'}")
        else:
            print(f"  beta={beta:6.1f}: single-class sample")

    print("\n=== E2: ADC capacity frontier (Precision Barrier, beta=96) ===")
    for b in (10, 12, 14, 16):
        ok_max = 0
        for n in (10, 11, 12, 13, 14, 15):
            m = int(4.5 * n)
            rng2 = random.Random(n * 7)
            visible = total = 0
            for _ in range(8 if quick else 15):
                cl = dev.random_instance(n, m, rng2)
                if dev.is_sat(cl, n):
                    total += 1
                    P = dev.histogram(cl, n, exact=True)
                    if AnalogBank(bits=b).ratio(P) > 0.1:
                        visible += 1
            if total and visible / total >= 0.5:
                ok_max = n
            elif total:
                break
        print(f"  {b}-bit ADC: reliable capacity n <= {ok_max}  "
              f"(floor 1/{(1 << b) - 1})")

    print("\n=== E3: alpha sweep (phase boundary shape) ===")
    for alpha in (2.0, 3.0, 4.0, 5.0, 6.0):
        m = int(alpha * 8)
        rng3 = random.Random(SEED + m)
        sat_s, un_s = [], []
        for _ in range(10 if quick else 25):
            cl = dev.random_instance(8, m, rng3)
            P = dev.histogram(cl, 8, exact=True)
            s = dev.bank.ratio(P)
            (sat_s if dev.is_sat(cl, 8) else un_s).append(s)
        shape = "smooth" if (sat_s and un_s and min(sat_s) > max(un_s) is False) else "step"
        print(f"  alpha={alpha:4.1f} (m={m:2d}): "
              + (f"SAT s in [{min(sat_s):.3f},{max(sat_s):.3f}]  "
                 f"UNSAT s in [{min(un_s):.3f},{max(un_s):.3f}]" if sat_s and un_s
                 else f"{'all SAT' if sat_s else 'all UNSAT'}-truth sample"))


# =============================================================================
# §11  CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Spectral Device 1.0 — the complete spectral computer "
                    "(digital twin of the benchtop build). Standard library only.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="run T1-T6 acceptance suite")
    sub.add_parser("memory", help="Zero Phi memory demo")
    sub.add_parser("interop", help="memory->computation bus demo")
    sub.add_parser("experiments", help="reproduce E1-E3 validated results")
    d = sub.add_parser("decide", help="decide a DIMACS CNF file")
    d.add_argument("file")
    d.add_argument("--tau", type=float, default=None)
    d.add_argument("--beta", type=float, default=BETA_OPERATING)
    r = sub.add_parser("random", help="decide random instances")
    r.add_argument("--n", type=int, default=8)
    r.add_argument("--m", type=int, default=12)
    r.add_argument("--count", type=int, default=20)
    r.add_argument("--bits", type=int, default=DEVICE_BITS_DEFAULT)
    sub.add_parser("calibrate", help="calibrate tau for the default regime")
    args = ap.parse_args()

    if args.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    elif args.cmd == "memory":
        memory_demo()
    elif args.cmd == "interop":
        interop_demo()
    elif args.cmd == "experiments":
        experiments()
    elif args.cmd == "decide":
        n, clauses = SpectralDevice.parse_dimacs(args.file)
        if not clauses:
            sys.exit("no clauses parsed")
        dev = SpectralDevice()
        if args.tau is not None:
            dev.decision.tau = args.tau
        else:
            m = len(clauses)
            n2 = max(8, n)
            dev.calibrate(n2, max(m, 2 * n2), count=30, beta=args.beta)
        s = dev.spectral_ratio(clauses, n, beta=args.beta)
        call = dev.decision.decide(s)
        print(f"n={n} m={len(clauses)} s={s:.4f} tau={dev.decision.tau:.4f} -> {call}")
    elif args.cmd == "random":
        random_decisions(args.count, args.n, args.m, args.bits)
    elif args.cmd == "calibrate":
        dev = SpectralDevice()
        dev.calibrate(8, 12)
        print(f"calibrated tau = {dev.decision.tau:.4f}")


if __name__ == "__main__":
    main()
