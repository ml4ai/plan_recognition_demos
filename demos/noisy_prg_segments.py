#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Search-and-Rescue HTN domain + segmented plan recognition demo.

This file contains two main parts:

1. **Domain model** (Unified-Planning HTN)

   * Types       : `Location`, `Robot`, `Person`
   * Fluents     : `at(robot, loc)`, `injured`, `treated`, `rescued`,
                   `fire_out`, `area_clear`, `comms_ok`, `damage_ok`
   * Primitive   : 14 instantaneous actions with explicit
                   pre-conditions / effects (`move_to_*`, `treat_victim`, …)
   * HTN Tasks   :
       ─ `RescueSurvivor`
       ─ `ExtinguishFire`
       ─ `EvacuateArea`
       ─ `RestoreCommunications`
       ─ `AssessDamage`
   * Hierarchy   : each top-level task has **one method**; each method is a
                   **totally ordered list** of primitives (two-layer HTN).

   Overlap: All plans start with a move action from *base*; some share
   the same first primitive, creating ambiguous prefixes for recognition.

2. **Plan recogniser** (`segment_recognition`)

   * Input       : list of observed primitive action names (may contain
                   noise such as `check_surroundings`) and may switch goals.
   * Alignment   : per-plan edit distance (insert / delete cost = 1,
                   match cost = 0) to evaluate how well a plan’s sequence
                   explains a contiguous observation slice.
   * Segmentation: dynamic programming (similar to text segmentation) chooses
                   break-points and plan assignments that **minimise total
                   alignment cost** over the full trace.
   * Output      : list of segments `(plan, start_idx, end_idx, probability)`
                   where probability is a soft-max over alignment costs for
                   the current slice.
   * No fixed noise / skip hyper-parameters are required; each insertion or
     deletion simply costs 1.

Test cases show: single-plan with noise, goal switching mid-trace,
ambiguous fragment, and heavy-noise scenario.

"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

# ===========================================================================
# 1.  Unified-Planning HTN domain
# ===========================================================================

from unified_planning.shortcuts import (
    BoolType,
    Fluent,
    InstantaneousAction,
    Not,
    Object,
    UserType,
)
from unified_planning.model.htn import HierarchicalProblem, Method, Task

# ---------------------------------------------------------------------------
# 1.1 Types & domain objects
# ---------------------------------------------------------------------------
Location: UserType = UserType("Location")
Robot: UserType = UserType("Robot")
Person: UserType = UserType("Person")

# Locations and entities
BASE      = Object("base", Location)
LOC_FIRE  = Object("loc_fire", Location)
LOC_AREA  = Object("loc_area", Location)
LOC_VICT  = Object("loc_victim", Location)
LOC_TOWER = Object("loc_tower", Location)
SITE1     = Object("site1", Location)
SITE2     = Object("site2", Location)

ROVER   = Object("rover", Robot)
VICTIM  = Object("victim1", Person)

# ---------------------------------------------------------------------------
# 1.2 Fluents (state variables)
# ---------------------------------------------------------------------------
at: Fluent          = Fluent("at", BoolType(), r=Robot, l=Location)
injured: Fluent     = Fluent("injured", BoolType())
treated: Fluent     = Fluent("treated", BoolType())
rescued: Fluent     = Fluent("rescued", BoolType())
fire_out: Fluent    = Fluent("fire_out", BoolType())
area_clear: Fluent  = Fluent("area_clear", BoolType())
comms_ok: Fluent    = Fluent("comms_ok", BoolType())
damage_ok: Fluent   = Fluent("damage_ok", BoolType())

# ---------------------------------------------------------------------------
# 1.3 Problem skeleton & initial state
# ---------------------------------------------------------------------------
problem: HierarchicalProblem = HierarchicalProblem("SAR_HTN")
problem.add_objects(
    [BASE, LOC_FIRE, LOC_AREA, LOC_VICT, LOC_TOWER, SITE1, SITE2, ROVER, VICTIM]
)
for fl in [at, injured, treated, rescued, fire_out, area_clear, comms_ok, damage_ok]:
    problem.add_fluent(fl)

problem.set_initial_value(at(ROVER, BASE), True)
problem.set_initial_value(injured(), True)
for fl in [treated, rescued, fire_out, area_clear, comms_ok, damage_ok]:
    problem.set_initial_value(fl(), False)

# ---------------------------------------------------------------------------
# 1.4 Primitive actions with explicit semantics
# ---------------------------------------------------------------------------


def make_drive(name: str, src: Object, dst: Object) -> InstantaneousAction:
    """Factory for drive actions: move `ROVER` from *src* to *dst*."""
    a = InstantaneousAction(name)
    a.add_precondition(at(ROVER, src))
    a.add_effect(at(ROVER, src), False)
    a.add_effect(at(ROVER, dst), True)
    return a


move_to_victim   = make_drive("move_to_victim", BASE, LOC_VICT)
move_to_fire     = make_drive("move_to_fire", BASE, LOC_FIRE)
move_to_area     = make_drive("move_to_area", BASE, LOC_AREA)
move_to_tower    = make_drive("move_to_tower", BASE, LOC_TOWER)
move_to_site1    = make_drive("move_to_site1", BASE, SITE1)
move_to_site2    = make_drive("move_to_site2", SITE1, SITE2)  # assumes SITE1 done

treat_victim = InstantaneousAction("treat_victim")
treat_victim.add_precondition(at(ROVER, LOC_VICT))
treat_victim.add_precondition(injured())
treat_victim.add_effect(injured(), False)
treat_victim.add_effect(treated(), True)

deliver_victim = InstantaneousAction("deliver_victim")
deliver_victim.add_precondition(at(ROVER, LOC_VICT))
deliver_victim.add_precondition(treated())
deliver_victim.add_effect(rescued(), True)
deliver_victim.add_effect(at(ROVER, LOC_VICT), False)
deliver_victim.add_effect(at(ROVER, BASE), True)

extinguish_fire = InstantaneousAction("extinguish_fire")
extinguish_fire.add_precondition(at(ROVER, LOC_FIRE))
extinguish_fire.add_precondition(Not(fire_out()))
extinguish_fire.add_effect(fire_out(), True)

evacuate_area = InstantaneousAction("evacuate_area")
evacuate_area.add_precondition(at(ROVER, LOC_AREA))
evacuate_area.add_precondition(Not(area_clear()))
evacuate_area.add_effect(area_clear(), True)

fix_comms = InstantaneousAction("fix_comms")
fix_comms.add_precondition(at(ROVER, LOC_TOWER))
fix_comms.add_precondition(Not(comms_ok()))
fix_comms.add_effect(comms_ok(), True)

survey_site1 = InstantaneousAction("survey_site1")
survey_site1.add_precondition(at(ROVER, SITE1))
survey_site1.add_effect(damage_ok(), False)  # partial flag

survey_site2 = InstantaneousAction("survey_site2")
survey_site2.add_precondition(at(ROVER, SITE2))
survey_site2.add_precondition(Not(damage_ok()))
survey_site2.add_effect(damage_ok(), True)

check_surroundings = InstantaneousAction("check_surroundings")  # pure noise

for prim in [
    move_to_victim,
    move_to_fire,
    move_to_area,
    move_to_tower,
    move_to_site1,
    move_to_site2,
    treat_victim,
    deliver_victim,
    extinguish_fire,
    evacuate_area,
    fix_comms,
    survey_site1,
    survey_site2,
    check_surroundings,
]:
    problem.add_action(prim)

# ---------------------------------------------------------------------------
# 1.5 Two-layer HTN methods
# ---------------------------------------------------------------------------
Rescue = Task("RescueSurvivor")
Extinguish = Task("ExtinguishFire")
Evacuate = Task("EvacuateArea")
RestoreComms = Task("RestoreCommunications")
Assess = Task("AssessDamage")
for t in [Rescue, Extinguish, Evacuate, RestoreComms, Assess]:
    problem.add_task(t)


def linear_method(name: str, root: Task, seq: List[InstantaneousAction]) -> None:
    """Attach a single, totally ordered method to *root*."""
    m = Method(name)
    m.set_task(root)
    prev = None
    for act in seq:
        st = m.add_subtask(act)
        if prev:
            m.set_ordered(prev, st)
        prev = st
    problem.add_method(m)


linear_method("m_rescue", Rescue, [move_to_victim, treat_victim, deliver_victim])
linear_method("m_fire", Extinguish, [move_to_fire, extinguish_fire])
linear_method("m_evac", Evacuate, [move_to_area, evacuate_area])
linear_method("m_comms", RestoreComms, [move_to_tower, fix_comms])
linear_method(
    "m_assess",
    Assess,
    [move_to_site1, survey_site1, move_to_site2, survey_site2],
)

# ===========================================================================
# 2.  Plan library (primitive sequences)  – used by recogniser
# ===========================================================================
PlanSeq = List[str]
PLAN_LIBRARY: Dict[str, PlanSeq] = {
    "RescueSurvivor": ["move_to_victim", "treat_victim", "deliver_victim"],
    "ExtinguishFire": ["move_to_fire", "extinguish_fire"],
    "EvacuateArea": ["move_to_area", "evacuate_area"],
    "RestoreCommunications": ["move_to_tower", "fix_comms"],
    "AssessDamage": [
        "move_to_site1",
        "survey_site1",
        "move_to_site2",
        "survey_site2",
    ],
}
NOISE = {"check_surroundings"}

# ===========================================================================
# 3.  Helper: edit-distance alignment
# ===========================================================================
def edit_distance(plan: PlanSeq, obs: PlanSeq) -> int:
    """Return min #insertions+deletions to align *plan* with *obs*."""
    n, m = len(plan), len(obs)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if plan[i - 1] == obs[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1])
    return dp[n][m]

# ===========================================================================
# 4.  Segmented recognition with goal switching
# ===========================================================================
Segment = Tuple[str, int, int, float]  # (plan, start_idx, end_idx, prob)


def segment_recognition(observations: PlanSeq) -> List[Segment]:
    """Segment *observations* into plan chunks with minimal alignment cost.

    Uses dynamic programming over observation indices.  For each start
    index i we consider every plan and every possible end index j ≥ i,
    compute the alignment cost of that slice, and choose the segmentation
    that minimises total cost to the end of the trace.
    """
    n = len(observations)
    cost: List[float] = [math.inf] * (n + 1)  # minimal cost from i→end
    best_plan: List[str | None] = [None] * (n + 1)
    best_break: List[int | None] = [None] * (n + 1)
    cost[n] = 0.0  # base case: no obs left ⇒ zero cost

    # DP backward
    for i in range(n - 1, -1, -1):
        for plan, seq in PLAN_LIBRARY.items():
            # grow segment endpoint
            for j in range(i, n):
                seg = observations[i : j + 1]
                # quick length filter (heuristic)
                if len(seg) > len(seq) + 3:
                    break
                c_align = edit_distance(seq, seg)
                total = c_align + cost[j + 1]
                if total < cost[i]:
                    cost[i] = total
                    best_plan[i] = plan
                    best_break[i] = j

    # Reconstruct segmentation and compute per-segment probability
    segments: List[Segment] = []
    idx = 0
    while idx < n and best_plan[idx] is not None:
        plan = best_plan[idx]
        end = best_break[idx]
        seg = observations[idx : end + 1]
        # local soft-max likelihood
        local_scores = {
            p: math.exp(-edit_distance(seq, seg)) for p, seq in PLAN_LIBRARY.items()
        }
        Z = sum(local_scores.values())
        prob = local_scores[plan] / Z if Z else 1.0
        segments.append((plan, idx, end, prob))
        idx = end + 1
    return segments

# ===========================================================================
# 5.  Demonstration tests
# ===========================================================================
def demo(title: str, trace: PlanSeq) -> None:
    """Run recogniser on *trace* and pretty-print segments."""
    print(f"\n=== {title} ===")
    print("Trace :", trace)
    for plan, s, e, p in segment_recognition(trace):
        print(f"  obs[{s}:{e}] -> {plan:24s}  P={p:.2f}")


if __name__ == "__main__":
    demo(
        "Single plan with noise",
        ["move_to_fire", "check_surroundings", "extinguish_fire"],
    )

    demo(
        "Rescue → Fire switch + noise",
        [
            "move_to_victim",
            "treat_victim",
            "check_surroundings",
            "move_to_fire",
            "extinguish_fire",
            "move_to_victim",
            "deliver_victim",
        ],
    )

    demo(
        "Ambiguous fragment (two actions)",
        ["treat_victim", "deliver_victim"],
    )

    demo(
        "AssessDamage with heavy noise",
        [
            "move_to_site1",
            "survey_site1",
            "check_surroundings",
            "move_to_site2",
            "survey_site2",
            "check_surroundings",
        ],
    )
