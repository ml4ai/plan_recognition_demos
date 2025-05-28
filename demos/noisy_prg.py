#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==================================================================
Search-and-Rescue HTN Domain + Noise-Tolerant Plan Recognition
==================================================================

► Domain summary
-----------------
We model a realistic disaster-response scenario as a Hierarchical Task
Network (HTN) in Unified Planning.  Primitive *actions* represent atomic
field operations; *compound tasks* capture high-level rescue goals, each
realised by one or more *methods* (decomposition recipes).

Object types
  Location, RoadSegment, Person, Vehicle

State fluents
  road_clear(segment)                 – bool  road passability
  trapped(person)                     – bool  victim pinned by rubble
  vehicles_available                  – int   free vehicles in fleet
  medical_kit_available               – bool  first-aid kit in stock
  comms_infra_down                    – bool  comms network totally down
  comms_equipment_available           – bool  portable comms kit ready

Primitive actions (selection)
  clear_debris(seg)                   – unblock a road
  free_victim(p)                      – remove rubble from victim
  administer_first_aid(p)             – consumes medical kit
  load_civilians(loc) / unload_civilians(loc)
  load_victim(p,loc)   / unload_victim(p,loc)
  load_supplies(loc)   / unload_supplies(loc)
  drive_vehicle(orig,dest)            – decrements vehicles_available
  deploy_comms_equipment(loc) / setup_link(loc) / test_comms(loc)
  repair_link(loc)

Compound tasks (five top-level plans)
  EvacuateCivilians(origin,dest)
      ├─ EvacuateDirect          (road already clear)
      └─ EvacuateWithClear       (clear debris first → then evacuate)

  RescueVictim(victim,loc,dest)
      ├─ RescueTrapped           (victim trapped)
      └─ RescueAccessible        (victim free)

  DeliverMedicalSupplies(origin,dest)
      ├─ DeliverDirect           (road clear)
      └─ DeliverWithClear        (clear road → deliver)

  ClearDebrisFromRoads()         (one method: clear both roads)

  EstablishCommLinks(loc)
      ├─ EstablishNewComm        (infrastructure down + portable kit)
      └─ RepairComm              (partial outage, just repair + test)

Each method specifies an **ordered** list of subtasks (primitive actions
above) and optional preconditions on world fluents, ensuring the planner
chooses the appropriate decomposition for the current state.

► Plan-recognition algorithm
----------------------------
Given a noisy observation trace O (a list of primitive-action strings),
we recognize which high-level plan the agent is *mostly* executing.

1.  **Offline plan templates**
    For each of the five top-level tasks we deterministically simulate
    the first applicable HTN method (respecting initial fluents) and
    output its primitive action list π.  This yields a canonical template
    plan per goal.

2.  **Sequence alignment**
    Compute the length of the Longest Common Subsequence (LCS) between
    π and O.
       LCS = max in-order overlap of actions
       missing = |π| − LCS   (plan actions not seen)
       extra   = |O| − LCS   (observed actions not in plan)

3.  **Likelihood scoring**
    Score(plan) = exp( − (missing + extra) )
    – every unexplained action incurs a cost; no fixed noise parameter
      is assumed.

4.  **Normalization**
    Prob(plan) = Score / Σ Scores   → proper probability distribution.

This simple edit-distance cost makes the recognizer robust to:
 • *noise actions* (extras) originating from other parallel activities
 • *missing observations* (sensor drop-outs)

The script prints the posterior over the five goals for several test
traces, demonstrating correct identification even with substantial noise.
"""

from __future__ import annotations

import math
from typing import Dict, List

# Unified-Planning core shortcuts
from unified_planning.shortcuts import (
    UserType,
    Fluent,
    InstantaneousAction,
    Object,
    BoolType,
    IntType,
    Not,
    GT,
)
# HTN-specific classes
from unified_planning.model.htn import HierarchicalProblem, Method, Task

# ---------------------------------------------------------------------------
# 1.  DOMAIN CONSTANTS AND TYPES
# ---------------------------------------------------------------------------

Location: UserType = UserType("Location")
Person: UserType = UserType("Person")
Vehicle: UserType = UserType("Vehicle")
RoadSegment: UserType = UserType("RoadSegment")

# Concrete objects
base = Object("base", Location)
site = Object("site", Location)
hospital = Object("hospital", Location)
shelter = Object("shelter", Location)

main_road = Object("main_road", RoadSegment)
alt_road = Object("alt_road", RoadSegment)

civ1 = Object("civ1", Person)
victim1 = Object("victim1", Person)
ambulance = Object("ambulance1", Vehicle)

# ---------------------------------------------------------------------------
# 2.  STATE FLUENTS
# ---------------------------------------------------------------------------

road_clear: Fluent = Fluent("road_clear", BoolType(), segment=RoadSegment)
trapped: Fluent = Fluent("trapped", BoolType(), person=Person)
vehicles_available: Fluent = Fluent("vehicles_available", IntType())
medical_kit_available: Fluent = Fluent("medical_kit_available", BoolType())
comms_infra_down: Fluent = Fluent("comms_infra_down", BoolType())
comms_equipment_available: Fluent = Fluent("comms_equipment_available", BoolType())

# ---------------------------------------------------------------------------
# 3.  BUILD HTN PROBLEM SKELETON
# ---------------------------------------------------------------------------

problem: HierarchicalProblem = HierarchicalProblem()
problem.add_objects(
    [
        base,
        site,
        hospital,
        shelter,
        main_road,
        alt_road,
        civ1,
        victim1,
        ambulance,
    ]
)
for fl in [
    road_clear,
    trapped,
    vehicles_available,
    medical_kit_available,
    comms_infra_down,
    comms_equipment_available,
]:
    problem.add_fluent(fl)

# ---------------------------------------------------------------------------
# 4.  PRIMITIVE ACTIONS (DEFINITIONS)
# ---------------------------------------------------------------------------

# ---- 4.1 debris clearing ---------------------------------------------------
clear_debris = InstantaneousAction("clear_debris", segment=RoadSegment)
seg = clear_debris.parameter("segment")
clear_debris.add_precondition(Not(road_clear(seg)))
clear_debris.add_effect(road_clear(seg), True)
problem.add_action(clear_debris)

# ---- 4.2 victim rescue primitives -----------------------------------------
free_victim = InstantaneousAction("free_victim", person=Person)
pv = free_victim.parameter("person")
free_victim.add_precondition(trapped(pv))
free_victim.add_effect(trapped(pv), False)
problem.add_action(free_victim)

administer_first_aid = InstantaneousAction("administer_first_aid", person=Person)
p_first = administer_first_aid.parameter("person")
administer_first_aid.add_precondition(medical_kit_available)
administer_first_aid.add_effect(medical_kit_available, False)  # consume kit
problem.add_action(administer_first_aid)

# ---- 4.3 loading / unloading humans ---------------------------------------
load_civilians = InstantaneousAction("load_civilians", loc=Location)
load_civilians.add_precondition(GT(vehicles_available, 0))
problem.add_action(load_civilians)

unload_civilians = InstantaneousAction("unload_civilians", loc=Location)
problem.add_action(unload_civilians)

load_victim = InstantaneousAction("load_victim", person=Person, loc=Location)
load_victim.add_precondition(GT(vehicles_available, 0))
problem.add_action(load_victim)

unload_victim = InstantaneousAction("unload_victim", person=Person, loc=Location)
problem.add_action(unload_victim)

# ---- 4.4 medical-supply logistics -----------------------------------------
load_supplies = InstantaneousAction("load_supplies", loc=Location)
load_supplies.add_precondition(GT(vehicles_available, 0))
problem.add_action(load_supplies)

unload_supplies = InstantaneousAction("unload_supplies", loc=Location)
problem.add_action(unload_supplies)

# ---- 4.5 driving (any vehicle) --------------------------------------------
drive_vehicle = InstantaneousAction("drive_vehicle", origin=Location, dest=Location)
o_par = drive_vehicle.parameter("origin")
d_par = drive_vehicle.parameter("dest")
# require critical road open (simplified)
drive_vehicle.add_precondition(road_clear(main_road))
drive_vehicle.add_precondition(GT(vehicles_available, 0))
drive_vehicle.add_effect(vehicles_available, vehicles_available - 1)
problem.add_action(drive_vehicle)

# ---- 4.6 communications setup ---------------------------------------------
deploy_comms = InstantaneousAction("deploy_comms_equipment", loc=Location)
deploy_comms.add_precondition(comms_infra_down)
deploy_comms.add_precondition(comms_equipment_available)
deploy_comms.add_effect(comms_equipment_available, False)  # kit consumed
problem.add_action(deploy_comms)

setup_link = InstantaneousAction("setup_link", loc=Location)
problem.add_action(setup_link)

test_comms = InstantaneousAction("test_comms", loc=Location)
problem.add_action(test_comms)

repair_link = InstantaneousAction("repair_link", loc=Location)
repair_link.add_precondition(Not(comms_infra_down))
problem.add_action(repair_link)

# ---------------------------------------------------------------------------
# 5.  COMPOUND TASKS (5 TOP-LEVEL PLANS)
# ---------------------------------------------------------------------------

Evacuate = Task("EvacuateCivilians", origin=Location, dest=Location)
Rescue = Task("RescueVictim", victim=Person, loc=Location, dest=Location)
Deliver = Task("DeliverMedicalSupplies", origin=Location, dest=Location)
ClearRoad = Task("ClearDebrisFromRoads")
CommSetup = Task("EstablishCommLinks", loc=Location)

for t in [Evacuate, Rescue, Deliver, ClearRoad, CommSetup]:
    problem.add_task(t)

# ---------------------------------------------------------------------------
# 6.  METHODS (DECOMPOSITIONS)
# ---------------------------------------------------------------------------

# ===== 6.1 Evacuation =======================================================
m_evac_direct = Method("EvacuateDirect", origin=Location, dest=Location)
m_evac_direct.set_task(Evacuate, m_evac_direct.parameter("origin"), m_evac_direct.parameter("dest"))
m_evac_direct.add_precondition(road_clear(main_road))
ev1 = m_evac_direct.add_subtask(load_civilians, m_evac_direct.parameter("origin"))
ev2 = m_evac_direct.add_subtask(drive_vehicle, m_evac_direct.parameter("origin"), m_evac_direct.parameter("dest"))
ev3 = m_evac_direct.add_subtask(unload_civilians, m_evac_direct.parameter("dest"))
m_evac_direct.set_ordered(ev1, ev2, ev3)
problem.add_method(m_evac_direct)

m_evac_clear = Method("EvacuateWithClear", origin=Location, dest=Location)
m_evac_clear.set_task(Evacuate, m_evac_clear.parameter("origin"), m_evac_clear.parameter("dest"))
ec1 = m_evac_clear.add_subtask(clear_debris, main_road)
ec2 = m_evac_clear.add_subtask(load_civilians, m_evac_clear.parameter("origin"))
ec3 = m_evac_clear.add_subtask(drive_vehicle, m_evac_clear.parameter("origin"), m_evac_clear.parameter("dest"))
ec4 = m_evac_clear.add_subtask(unload_civilians, m_evac_clear.parameter("dest"))
m_evac_clear.set_ordered(ec1, ec2, ec3, ec4)
problem.add_method(m_evac_clear)

# ===== 6.2 Victim Rescue ====================================================
m_rescue_trapped = Method("RescueTrapped", victim=Person, loc=Location, dest=Location)
m_rescue_trapped.set_task(Rescue, m_rescue_trapped.parameter("victim"), m_rescue_trapped.parameter("loc"),
                          m_rescue_trapped.parameter("dest"))
m_rescue_trapped.add_precondition(trapped(m_rescue_trapped.parameter("victim")))
rt1 = m_rescue_trapped.add_subtask(free_victim, m_rescue_trapped.parameter("victim"))
rt2 = m_rescue_trapped.add_subtask(administer_first_aid, m_rescue_trapped.parameter("victim"))
rt3 = m_rescue_trapped.add_subtask(clear_debris, alt_road)
rt4 = m_rescue_trapped.add_subtask(load_victim, m_rescue_trapped.parameter("victim"), m_rescue_trapped.parameter("loc"))
rt5 = m_rescue_trapped.add_subtask(drive_vehicle, m_rescue_trapped.parameter("loc"), m_rescue_trapped.parameter("dest"))
rt6 = m_rescue_trapped.add_subtask(unload_victim, m_rescue_trapped.parameter("victim"),
                                   m_rescue_trapped.parameter("dest"))
m_rescue_trapped.set_ordered(rt1, rt2, rt3, rt4, rt5, rt6)
problem.add_method(m_rescue_trapped)

m_rescue_clear = Method("RescueAccessible", victim=Person, loc=Location, dest=Location)
m_rescue_clear.set_task(Rescue, m_rescue_clear.parameter("victim"), m_rescue_clear.parameter("loc"),
                        m_rescue_clear.parameter("dest"))
m_rescue_clear.add_precondition(Not(trapped(m_rescue_clear.parameter("victim"))))
ra1 = m_rescue_clear.add_subtask(clear_debris, alt_road)
ra2 = m_rescue_clear.add_subtask(administer_first_aid, m_rescue_clear.parameter("victim"))
ra3 = m_rescue_clear.add_subtask(load_victim, m_rescue_clear.parameter("victim"), m_rescue_clear.parameter("loc"))
ra4 = m_rescue_clear.add_subtask(drive_vehicle, m_rescue_clear.parameter("loc"), m_rescue_clear.parameter("dest"))
ra5 = m_rescue_clear.add_subtask(unload_victim, m_rescue_clear.parameter("victim"), m_rescue_clear.parameter("dest"))
m_rescue_clear.set_ordered(ra1, ra2, ra3, ra4, ra5)
problem.add_method(m_rescue_clear)

# ===== 6.3 Medical Supply Delivery ==========================================
m_deliver_direct = Method("DeliverDirect", origin=Location, dest=Location)
m_deliver_direct.set_task(Deliver, m_deliver_direct.parameter("origin"), m_deliver_direct.parameter("dest"))
dd1 = m_deliver_direct.add_subtask(load_supplies, m_deliver_direct.parameter("origin"))
dd2 = m_deliver_direct.add_subtask(drive_vehicle, m_deliver_direct.parameter("origin"),
                                   m_deliver_direct.parameter("dest"))
dd3 = m_deliver_direct.add_subtask(unload_supplies, m_deliver_direct.parameter("dest"))
m_deliver_direct.set_ordered(dd1, dd2, dd3)
problem.add_method(m_deliver_direct)

m_deliver_clear = Method("DeliverWithClear", origin=Location, dest=Location)
m_deliver_clear.set_task(Deliver, m_deliver_clear.parameter("origin"), m_deliver_clear.parameter("dest"))
dc1 = m_deliver_clear.add_subtask(clear_debris, main_road)
dc2 = m_deliver_clear.add_subtask(load_supplies, m_deliver_clear.parameter("origin"))
dc3 = m_deliver_clear.add_subtask(drive_vehicle, m_deliver_clear.parameter("origin"), m_deliver_clear.parameter("dest"))
dc4 = m_deliver_clear.add_subtask(unload_supplies, m_deliver_clear.parameter("dest"))
m_deliver_clear.set_ordered(dc1, dc2, dc3, dc4)
problem.add_method(m_deliver_clear)

# ===== 6.4 Global Debris Removal ============================================
m_clear_roads = Method("ClearAllDebris")
m_clear_roads.set_task(ClearRoad)
cr1 = m_clear_roads.add_subtask(clear_debris, main_road)
cr2 = m_clear_roads.add_subtask(clear_debris, alt_road)
m_clear_roads.set_ordered(cr1, cr2)
problem.add_method(m_clear_roads)

# ===== 6.5 Communications Restoration ======================================
m_comm_deploy = Method("EstablishNewComm", loc=Location)
m_comm_deploy.set_task(CommSetup, m_comm_deploy.parameter("loc"))
m_comm_deploy.add_precondition(comms_infra_down)
m_comm_deploy.add_precondition(comms_equipment_available)
cd1 = m_comm_deploy.add_subtask(deploy_comms, m_comm_deploy.parameter("loc"))
cd2 = m_comm_deploy.add_subtask(setup_link, m_comm_deploy.parameter("loc"))
cd3 = m_comm_deploy.add_subtask(test_comms, m_comm_deploy.parameter("loc"))
m_comm_deploy.set_ordered(cd1, cd2, cd3)
problem.add_method(m_comm_deploy)

m_comm_repair = Method("RepairComm", loc=Location)
m_comm_repair.set_task(CommSetup, m_comm_repair.parameter("loc"))
m_comm_repair.add_precondition(Not(comms_infra_down))
rp1 = m_comm_repair.add_subtask(repair_link, m_comm_repair.parameter("loc"))
rp2 = m_comm_repair.add_subtask(test_comms, m_comm_repair.parameter("loc"))
m_comm_repair.set_ordered(rp1, rp2)
problem.add_method(m_comm_repair)

# ---------------------------------------------------------------------------
# 7.  INITIAL STATE (GLOBAL SCENARIO)
# ---------------------------------------------------------------------------

problem.set_initial_value(road_clear(main_road), False)
problem.set_initial_value(road_clear(alt_road), False)
problem.set_initial_value(trapped(victim1), True)
problem.set_initial_value(vehicles_available, 2)
problem.set_initial_value(medical_kit_available, True)
problem.set_initial_value(comms_infra_down, True)
problem.set_initial_value(comms_equipment_available, True)

# ---------------------------------------------------------------------------
# 8.  SIMPLE SIMULATIVE PLAN GENERATION
# ---------------------------------------------------------------------------

StateDict = Dict[str, bool | int]  # local helper type alias
Plan = List[str]


def generate_plan(task_name: str, state: StateDict) -> Plan:
    """
    Very lightweight *symbolic* decomposition:
    chooses the first applicable method for the high-level task
    and appends primitive action strings to a list.

    Parameters
    ----------
    task_name : str
        One of the five top-level plans.
    state : StateDict
        Mutable dictionary with booleans / ints representing world state.

    Returns
    -------
    Plan
        Ordered list of primitive action names (with arguments) expected
        for that task in the given state.
    """
    plan: Plan = []

    # -- Evacuation ----------------------------------------------------------
    if task_name == "EvacuateCivilians":
        if not state["road_clear_main"]:
            plan.append("clear_debris(main_road)")
            state["road_clear_main"] = True
        plan.extend(
            [
                "load_civilians(site)",
                "drive_vehicle(site, shelter)",
                "unload_civilians(shelter)",
            ]
        )
        state["vehicles"] -= 1

    # -- Rescue Victim -------------------------------------------------------
    elif task_name == "RescueVictim":
        if state["trapped_victim"]:
            plan.append("free_victim(victim1)")
            state["trapped_victim"] = False
        if state["kit_available"]:
            plan.append("administer_first_aid(victim1)")
            state["kit_available"] = False
        if not state["road_clear_alt"]:
            plan.append("clear_debris(alt_road)")
            state["road_clear_alt"] = True
        plan.extend(
            [
                "load_victim(victim1, site)",
                "drive_vehicle(site, hospital)",
                "unload_victim(victim1, hospital)",
            ]
        )
        state["vehicles"] -= 1

    # -- Deliver Supplies ----------------------------------------------------
    elif task_name == "DeliverMedicalSupplies":
        if not state["road_clear_main"]:
            plan.append("clear_debris(main_road)")
            state["road_clear_main"] = True
        plan.extend(
            [
                "load_supplies(base)",
                "drive_vehicle(base, site)",
                "unload_supplies(site)",
            ]
        )
        state["vehicles"] -= 1

    # -- Clear Debris Globally ----------------------------------------------
    elif task_name == "ClearDebrisFromRoads":
        if not state["road_clear_main"]:
            plan.append("clear_debris(main_road)")
            state["road_clear_main"] = True
        if not state["road_clear_alt"]:
            plan.append("clear_debris(alt_road)")
            state["road_clear_alt"] = True

    # -- Establish Communications -------------------------------------------
    elif task_name == "EstablishCommLinks":
        if state["comms_down"]:
            if state["comms_kit"]:
                plan.append("deploy_comms_equipment(site)")
                state["comms_kit"] = False
            plan.extend(["setup_link(site)", "test_comms(site)"])
            state["comms_down"] = False
        else:
            plan.extend(["repair_link(site)", "test_comms(site)"])
            state["comms_down"] = False

    else:
        raise ValueError(f"Unknown task name: {task_name}")

    return plan


# ---------------------------------------------------------------------------
# 9.  NOISE-TOLERANT PLAN RECOGNITION
# ---------------------------------------------------------------------------

def recognize(observed: Plan) -> Dict[str, float]:
    """
    Compute a probability distribution over the five plans
    given an observed (possibly noisy) action trace.

    The score for each plan P is exp(-(missing+extra)),
    where *missing*  = plan actions not observed (in-order LCS),
          *extra*    = observed actions not in plan.

    Parameters
    ----------
    observed : Plan
        Sequence of primitive action strings seen by the observer.

    Returns
    -------
    Dict[str, float]
        Mapping {plan_name -> posterior probability}.
    """
    # shared initial state snapshot
    base_state: StateDict = {
        "road_clear_main": False,
        "road_clear_alt": False,
        "trapped_victim": True,
        "vehicles": 2,
        "kit_available": True,
        "comms_down": True,
        "comms_kit": True,
    }

    task_names: List[str] = [
        "EvacuateCivilians",
        "RescueVictim",
        "DeliverMedicalSupplies",
        "ClearDebrisFromRoads",
        "EstablishCommLinks",
    ]

    scores: Dict[str, float] = {}

    for t_name in task_names:
        st = base_state.copy()
        plan_seq = generate_plan(t_name, st)

        # --- longest common subsequence length -----------------------------
        m, n = len(plan_seq), len(observed)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if plan_seq[i - 1] == observed[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        lcs = dp[m][n]

        missing = m - lcs
        extra = n - lcs
        scores[t_name] = math.exp(-(missing + extra))

    # --- normalize ----------------------------------------------------------
    tot = sum(scores.values())
    if tot == 0.0:  # degenerate (empty observations)
        uniform = 1.0 / len(scores)
        return {k: uniform for k in scores}

    return {k: v / tot for k, v in scores.items()}


# ---------------------------------------------------------------------------
# 10.  QUICK TEST SCENARIOS
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_cases: Dict[str, Plan] = {
        "Evacuation trace": [
            "clear_debris(main_road)",
            "load_civilians(site)",
            "drive_vehicle(site, shelter)",
            "unload_civilians(shelter)",
        ],
        "Rescue trace w/ noise": [
            "free_victim(victim1)",
            "administer_first_aid(victim1)",
            "load_supplies(base)",  # noise
            "clear_debris(alt_road)",
            "load_victim(victim1, site)",
            "setup_link(site)",  # noise
            "drive_vehicle(site, hospital)",
            "unload_victim(victim1, hospital)",
        ],
        "Delivery (missing load)": [
            "clear_debris(main_road)",
            "drive_vehicle(base, site)",
            "unload_supplies(site)",
        ],
        "Comm setup + extra clear": [
            "deploy_comms_equipment(site)",
            "setup_link(site)",
            "test_comms(site)",
            "clear_debris(main_road)",  # noise
        ],
    }

    for title, obs in test_cases.items():
        probs = recognize(obs)
        print(f"\n=== {title} ===")
        print("Observed:", obs)
        for plan, p in sorted(probs.items(), key=lambda x: -x[1]):
            print(f"  {plan:<26}  {p:.4f}")
