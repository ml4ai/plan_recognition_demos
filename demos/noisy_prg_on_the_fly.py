#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
incremental_sar_recognition.py

This script extends the SAR HTN domain with an **incremental plan
recogniser**.  After *every* new action in the observation stream it
prints:

    PlanName : P(plan | observations_so_far)

Key idea
--------
For each prefix O₁ … O_k we compute the minimal edit-distance alignment
between the *entire* primitive sequence of each plan π and the prefix
(observations are allowed to start mid-plan and include noise).  A
soft-max over (–cost) gives the posterior distribution.

Author: ChatGPT-o3
"""

from __future__ import annotations

import math
from typing import Dict, List

# ---------------------------------------------------------------------------
# 0.  ===== Domain definition (identical to previous answer) ================
# ---------------------------------------------------------------------------
from unified_planning.shortcuts import (
    BoolType,
    Fluent,
    InstantaneousAction,
    Not,
    Object,
    UserType,
)
from unified_planning.model.htn import HierarchicalProblem, Method, Task

# -- Types & objects
Location: UserType = UserType("Location")
Robot: UserType = UserType("Robot")
Person: UserType = UserType("Person")

BASE = Object("base", Location)
LOC_FIRE = Object("loc_fire", Location)
LOC_AREA = Object("loc_area", Location)
LOC_VICT = Object("loc_victim", Location)
LOC_TOWER = Object("loc_tower", Location)
SITE1 = Object("site1", Location)
SITE2 = Object("site2", Location)

ROVER = Object("rover", Robot)
VICTIM = Object("victim1", Person)

# -- Fluents
at = Fluent("at", BoolType(), r=Robot, l=Location)
injured = Fluent("injured", BoolType())
treated = Fluent("treated", BoolType())
rescued = Fluent("rescued", BoolType())
fire_out = Fluent("fire_out", BoolType())
area_clear = Fluent("area_clear", BoolType())
comms_ok = Fluent("comms_ok", BoolType())
damage_ok = Fluent("damage_ok", BoolType())

# -- Problem skeleton
prob: HierarchicalProblem = HierarchicalProblem("SAR_HTN")
prob.add_objects(
    [BASE, LOC_FIRE, LOC_AREA, LOC_VICT, LOC_TOWER, SITE1, SITE2, ROVER, VICTIM]
)
for fl in [at, injured, treated, rescued, fire_out, area_clear, comms_ok, damage_ok]:
    prob.add_fluent(fl)

prob.set_initial_value(at(ROVER, BASE), True)
prob.set_initial_value(injured(), True)
for fl in [treated, rescued, fire_out, area_clear, comms_ok, damage_ok]:
    prob.set_initial_value(fl(), False)

# -- Primitive action factory helpers ---------------------------------------
def _drive(name: str, src: Object, dst: Object) -> InstantaneousAction:
    act = InstantaneousAction(name)
    act.add_precondition(at(ROVER, src))
    act.add_effect(at(ROVER, src), False)
    act.add_effect(at(ROVER, dst), True)
    return act


move_to_victim = _drive("move_to_victim", BASE, LOC_VICT)
move_to_fire = _drive("move_to_fire", BASE, LOC_FIRE)
move_to_area = _drive("move_to_area", BASE, LOC_AREA)
move_to_tower = _drive("move_to_tower", BASE, LOC_TOWER)
move_to_site1 = _drive("move_to_site1", BASE, SITE1)
move_to_site2 = _drive("move_to_site2", SITE1, SITE2)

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
survey_site1.add_effect(damage_ok(), False)

survey_site2 = InstantaneousAction("survey_site2")
survey_site2.add_precondition(at(ROVER, SITE2))
survey_site2.add_precondition(Not(damage_ok()))
survey_site2.add_effect(damage_ok(), True)

check_surroundings = InstantaneousAction("check_surroundings")

# add primitives to problem (not strictly needed for recognition, but keeps model complete)
for a in [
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
    prob.add_action(a)

# -- Tasks & linear methods --------------------------------------------------
Rescue = Task("RescueSurvivor")
Extinguish = Task("ExtinguishFire")
Evacuate = Task("EvacuateArea")
RestoreComms = Task("RestoreCommunications")
Assess = Task("AssessDamage")
for t in [Rescue, Extinguish, Evacuate, RestoreComms, Assess]:
    prob.add_task(t)


def _add_method(root: Task, seq: List[InstantaneousAction]) -> None:
    m = Method(f"m_{root.name}")
    m.set_task(root)
    prev = None
    for act in seq:
        st = m.add_subtask(act)
        if prev:
            m.set_ordered(prev, st)
        prev = st
    prob.add_method(m)


_add_method(Rescue, [move_to_victim, treat_victim, deliver_victim])
_add_method(Extinguish, [move_to_fire, extinguish_fire])
_add_method(Evacuate, [move_to_area, evacuate_area])
_add_method(RestoreComms, [move_to_tower, fix_comms])
_add_method(Assess, [move_to_site1, survey_site1, move_to_site2, survey_site2])

# ---------------------------------------------------------------------------
# 2.  Plan library (primitive sequences)
# ---------------------------------------------------------------------------
Plan = List[str]
PLAN_LIBRARY: Dict[str, Plan] = {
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

# ---------------------------------------------------------------------------
# 3.  Alignment: edit distance
# ---------------------------------------------------------------------------
def edit_distance(plan: Plan, obs: Plan) -> int:
    """Return minimal insert/delete cost to align `plan` with `obs`."""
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

# ---------------------------------------------------------------------------
# 4.  Prefix-based probability distribution
# ---------------------------------------------------------------------------
def prefix_posteriors(prefix: Plan) -> Dict[str, float]:
    """Compute P(plan | prefix) for each plan."""
    costs = {p: edit_distance(seq, prefix) for p, seq in PLAN_LIBRARY.items()}
    min_c = min(costs.values())
    scores = {p: math.exp(-(c - min_c)) for p, c in costs.items()}
    Z = sum(scores.values())
    return {p: scores[p] / Z for p in PLAN_LIBRARY}

# ---------------------------------------------------------------------------
# 5.  Demo: print distribution after each observation
# ---------------------------------------------------------------------------
def incremental_demo(title: str, stream: Plan) -> None:
    """Show probability trajectory for the given observation stream."""
    print(f"\n=== {title} ===")
    prefix: Plan = []
    for obs in stream:
        prefix.append(obs)
        probs = prefix_posteriors(prefix)
        print(f"After observing {obs!r}:")
        for plan, pr in sorted(probs.items(), key=lambda x: -x[1]):
            print(f"  {plan:<24} P={pr:.2f}")
        print("-" * 40)


if __name__ == "__main__":
    # Example: Rescue plan with noisy check + later switch to fire mission
    incremental_demo(
        "Rescue then Fire switch with noise",
        [
            "move_to_victim",
            "treat_victim",
            "check_surroundings",
            "move_to_fire",
            "extinguish_fire",
        ],
    )

    # Example: purely AssessDamage plan with two noise checks
    incremental_demo(
        "AssessDamage with intermittent noise",
        [
            "move_to_site1",
            "survey_site1",
            "check_surroundings",
            "move_to_site2",
            "survey_site2",
            "check_surroundings",
        ],
    )
