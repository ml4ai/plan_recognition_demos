#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Search-and-Rescue HTN  ·  Incremental Noise-Tolerant Plan Recognition
=====================================================================

HTN hierarchy (2 layers)
------------------------
          ┌────────── top-level task (mission)  ──────────┐
          │                                               │
MobilizeTeam         —linear→ alert_team → prepare_gear
SearchMission(P)     —linear→ MobilizeTeam ▸ travel(base,site) ▸ search_area
RescueMission(P)     —linear→ MobilizeTeam ▸ travel        ▸ search_area
                                          ▸ extricate_victim(P)
                                          ▸ provide_first_aid(P)
                                          ▸ transport_victim(P)
MedicalAssistance(P) —linear→ MobilizeTeam ▸ travel        ▸ provide_first_aid(P)
                                          ▸ transport_victim(P)
EvacuateArea(site)   —linear→ MobilizeTeam ▸ travel        ▸ search_area ▸ evacuate
SupplyMission(site)  —linear→ MobilizeTeam ▸ load_supplies ▸ travel ▸ deliver_supplies

Primitive fluents
-----------------
team_alerted, team_mobilized              : mobilisation status
at_location(loc)                          : team position
supplies_loaded                           : boolean flag
target_found(person), received_aid(person): rescue progress flags
survivors_evacuated, supplies_delivered   : success flags

Primitive actions
-----------------
Each action lists concrete pre-conditions / effects (see code).

Plan-recognition algorithm
--------------------------
Maintains a belief state over pairs (plan_name, progress_index).
For each new observation *o* it:
  • either matches *o* to some future action of a plan (skipping
    unobserved plan actions with probability *skip_prob* per skip), or
  • treats *o* as *noise* w.p. *noise_prob*.
Beliefs are renormalized after every step → yields a probability
distribution *P(plan | observations[:t])* that evolves incrementally.

Fully typed and ready to run with Unified-Planning ≥ 0.9.
"""

# Domain Modeling: Search-and-Rescue HTN Problem using Unified Planning
from unified_planning.shortcuts import *
from unified_planning.model.htn import HierarchicalProblem, Method

# Define types for our domain
Location = UserType("Location")
Person = UserType("Person")

# Create a hierarchical planning problem instance
problem = HierarchicalProblem("search_and_rescue")

# Define objects (a base location, an incident site, and one victim person)
base = problem.add_object("base", Location)
site = problem.add_object("site", Location)
victim = problem.add_object("victim1", Person)

# Define fluents (state variables) for relevant conditions
team_alerted = problem.add_fluent("team_alerted", BoolType(), default_initial_value=False)
team_mobilized = problem.add_fluent("team_mobilized", BoolType(), default_initial_value=False)
at_location = Fluent("at_location", BoolType(), loc=Location)  # team at a given Location
problem.add_fluent(at_location, default_initial_value=False)
supplies_loaded = problem.add_fluent("supplies_loaded", BoolType(), default_initial_value=False)
target_found = Fluent("target_found", BoolType(), person=Person)  # target person found
problem.add_fluent(target_found, default_initial_value=False)
received_aid = Fluent("received_aid", BoolType(), person=Person)  # person has received first aid
problem.add_fluent(received_aid, default_initial_value=False)
survivors_evacuated = problem.add_fluent("survivors_evacuated", BoolType(), default_initial_value=False)
supplies_delivered = problem.add_fluent("supplies_delivered", BoolType(), default_initial_value=False)

# Define primitive actions with preconditions and effects

# 1. Alert the rescue team (part of mobilization)
alert_team = InstantaneousAction("alert_team")
# Precondition: team not already alerted
alert_team.add_precondition(Not(team_alerted()))
# Effect: team becomes alerted
alert_team.add_effect(team_alerted(), True)
problem.add_action(alert_team)

# 2. Prepare gear (completes mobilization of team)
prepare_gear = InstantaneousAction("prepare_gear")
# Precondition: team has been alerted
prepare_gear.add_precondition(team_alerted())
# Effect: team is now fully mobilized
prepare_gear.add_effect(team_mobilized(), True)
problem.add_action(prepare_gear)

# 3. Travel to a location (from -> to)
travel = InstantaneousAction("travel", from_loc=Location, to_loc=Location)
from_loc = travel.parameter("from_loc")
to_loc = travel.parameter("to_loc")
# Precondition: team is mobilized and currently at from_loc, and not already at to_loc
travel.add_precondition(team_mobilized())
travel.add_precondition(at_location(from_loc))
travel.add_precondition(Not(at_location(to_loc)))
# Effect: move team from 'from_loc' to 'to_loc'
travel.add_effect(at_location(from_loc), False)
travel.add_effect(at_location(to_loc), True)
problem.add_action(travel)

# 4. Load supplies (before transport mission)
load_supplies = InstantaneousAction("load_supplies")
# Precondition: team mobilized at base with no supplies loaded yet
load_supplies.add_precondition(team_mobilized())
load_supplies.add_precondition(at_location(base))
load_supplies.add_precondition(Not(supplies_loaded()))
# Effect: supplies are loaded and ready
load_supplies.add_effect(supplies_loaded(), True)
problem.add_action(load_supplies)

# 5. Search an area for a victim or survivors
search_area = InstantaneousAction("search_area")
# Precondition: team is at the incident site and target not yet found
search_area.add_precondition(at_location(site))
search_area.add_precondition(Not(target_found(victim)))
# Effect: target person (victim) is found as a result of the search
search_area.add_effect(target_found(victim), True)
problem.add_action(search_area)

# 6. Extricate a victim (rescue from entrapment)
extricate_victim = InstantaneousAction("extricate_victim", who=Person)
who = extricate_victim.parameter("who")
# Precondition: team at site and victim located (found)
extricate_victim.add_precondition(at_location(site))
extricate_victim.add_precondition(target_found(who))
# Effect: (For simplicity, we assume no explicit new fluent; victim is now free)
# (We could set a fluent like victim_free, but we omit it for brevity.)
problem.add_action(extricate_victim)

# 7. Provide first aid to an injured person
provide_first_aid = InstantaneousAction("provide_first_aid", who=Person)
p = provide_first_aid.parameter("who")
# Precondition: team is at the site (we assume victim accessible; if rescue needed, extrication was done)
provide_first_aid.add_precondition(at_location(site))
# Effect: the person has received first aid (is stabilized)
provide_first_aid.add_effect(received_aid(p), True)
problem.add_action(provide_first_aid)

# 8. Evacuate survivors from the area
evacuate = InstantaneousAction("evacuate")
# Precondition: team at site and at least one survivor/victim has been found
evacuate.add_precondition(at_location(site))
evacuate.add_precondition(target_found(victim))
# Effect: all survivors in the area are evacuated to safety (mission success)
evacuate.add_effect(survivors_evacuated(), True)
problem.add_action(evacuate)

# 9. Deliver supplies at the site
deliver_supplies = InstantaneousAction("deliver_supplies")
# Precondition: team at site with supplies loaded
deliver_supplies.add_precondition(at_location(site))
deliver_supplies.add_precondition(supplies_loaded())
# Effect: supplies are delivered (mission success)
deliver_supplies.add_effect(supplies_delivered(), True)
problem.add_action(deliver_supplies)

# 10. Transport a victim back to base (after rescue/first-aid)
transport_victim = InstantaneousAction("transport_victim", who=Person)
w = transport_victim.parameter("who")
# Precondition: team at site and victim has received first aid (is stabilized for transport)
transport_victim.add_precondition(at_location(site))
transport_victim.add_precondition(received_aid(w))
# Effect: team (with victim) returns to base (for simplicity, we move team back to base)
transport_victim.add_effect(at_location(site), False)
transport_victim.add_effect(at_location(base), True)
problem.add_action(transport_victim)

# Set initial state (initial fluents values)
problem.set_initial_value(at_location(base), True)  # team starts at base
problem.set_initial_value(at_location(site), False)  # team not at site initially
# (All other fluents like team_alerted, team_mobilized, target_found, etc. are False by default)

# Define HTN tasks (top-level mission types and subtasks)
mobilize_task = problem.add_task("MobilizeTeam")  # task to mobilize the rescue team
search_task = problem.add_task("SearchMission", person=Person)  # mission to search for a missing person
rescue_task = problem.add_task("RescueMission", person=Person)  # mission to rescue a trapped person
medical_task = problem.add_task("MedicalAssistance", person=Person)  # mission to provide medical aid to a person
evac_task = problem.add_task("EvacuateArea", area=Location)  # mission to evacuate everyone from an area
supply_task = problem.add_task("SupplyMission", destination=Location)  # mission to deliver supplies to a location

# Define methods to decompose each task into subtasks/actions (HTN methods)

# Method for MobilizeTeam: decompose into alert_team then prepare_gear
mobilize_method = Method("mobilize_team_method")
mobilize_method.set_task(mobilize_task)  # no parameters
# Subtasks: first alert the team, then prepare gear
m1 = mobilize_method.add_subtask(alert_team)
m2 = mobilize_method.add_subtask(prepare_gear)
mobilize_method.set_ordered(m1, m2)
problem.add_method(mobilize_method)

# Method for SearchMission(person): mobilize -> travel to site -> search area
search_method = Method("search_method", person=Person)
search_method.set_task(search_task, search_method.parameter("person"))
# Only execute if the person isn't already found
search_method.add_precondition(Not(target_found(search_method.parameter("person"))))
# Subtasks in order: mobilize team, travel from base to site, then search the area
s1 = search_method.add_subtask(mobilize_task)
s2 = search_method.add_subtask(travel, base, site)
s3 = search_method.add_subtask(search_area)
search_method.set_ordered(s1, s2)
search_method.set_ordered(s2, s3)
problem.add_method(search_method)

# Method for RescueMission(person): mobilize -> travel -> search -> extricate -> first aid -> transport
rescue_method = Method("rescue_method", person=Person)
rescue_method.set_task(rescue_task, rescue_method.parameter("person"))
# Subtasks in sequence for a full rescue operation:
r1 = rescue_method.add_subtask(mobilize_task)
r2 = rescue_method.add_subtask(travel, base, site)
r3 = rescue_method.add_subtask(search_area)
r4 = rescue_method.add_subtask(extricate_victim, rescue_method.parameter("person"))
r5 = rescue_method.add_subtask(provide_first_aid, rescue_method.parameter("person"))
r6 = rescue_method.add_subtask(transport_victim, rescue_method.parameter("person"))
# Order all subtasks sequentially
rescue_method.set_ordered(r1, r2)
rescue_method.set_ordered(r2, r3)
rescue_method.set_ordered(r3, r4)
rescue_method.set_ordered(r4, r5)
rescue_method.set_ordered(r5, r6)
problem.add_method(rescue_method)

# Method for MedicalAssistance(person): mobilize -> travel -> first aid -> transport
medical_method = Method("medical_method", person=Person)
medical_method.set_task(medical_task, medical_method.parameter("person"))
# Sequence: mobilize team, travel to site, then provide first aid and transport the victim
m1 = medical_method.add_subtask(mobilize_task)
m2 = medical_method.add_subtask(travel, base, site)
m3 = medical_method.add_subtask(provide_first_aid, medical_method.parameter("person"))
m4 = medical_method.add_subtask(transport_victim, medical_method.parameter("person"))
medical_method.set_ordered(m1, m2)
medical_method.set_ordered(m2, m3)
medical_method.set_ordered(m3, m4)
problem.add_method(medical_method)

# Method for EvacuateArea(location): mobilize -> travel -> search -> evacuate
evac_method = Method("evacuate_method", area=Location)
evac_method.set_task(evac_task, evac_method.parameter("area"))
# Sequence: mobilize team, travel to the area, search for survivors, then evacuate them
e1 = evac_method.add_subtask(mobilize_task)
e2 = evac_method.add_subtask(travel, base, evac_method.parameter("area"))
e3 = evac_method.add_subtask(search_area)
e4 = evac_method.add_subtask(evacuate)
evac_method.set_ordered(e1, e2)
evac_method.set_ordered(e2, e3)
evac_method.set_ordered(e3, e4)
problem.add_method(evac_method)

# Method for SupplyMission(destination): mobilize -> load supplies -> travel -> deliver
supply_method = Method("supply_method", destination=Location)
supply_method.set_task(supply_task, supply_method.parameter("destination"))
# Sequence: mobilize team, load supplies at base, travel to destination, then deliver supplies
p1 = supply_method.add_subtask(mobilize_task)
p2 = supply_method.add_subtask(load_supplies)
p3 = supply_method.add_subtask(travel, base, supply_method.parameter("destination"))
p4 = supply_method.add_subtask(deliver_supplies)
supply_method.set_ordered(p1, p2)
supply_method.set_ordered(p2, p3)
supply_method.set_ordered(p3, p4)
problem.add_method(supply_method)

# (No explicit initial task network is set here, as we will use the plan library for recognition rather than solve a specific goal)

# Plan Recognition Algorithm (incremental, probabilistic)
from typing import List, Dict, Tuple


class PlanRecognizer:
    """
    Incremental plan recognition for the SAR domain.
    Maintains a belief state over possible top-level plans and updates it with each observed action.
    This algorithm considers all possible ways an observation could align to each plan (including being a noisy action):contentReference[oaicite:0]{index=0}.
    """

    def __init__(self, plans: Dict[str, List[str]], skip_prob: float = 0.5, noise_prob: float = 0.1):
        # Store known plan sequences (list of action names for each top-level plan)
        self.plans = plans
        # Initialize belief state: each plan at position 0 (start) with equal prior probability
        self.state: Dict[Tuple[str, int], float] = {}
        self.plan_names: List[str] = list(plans.keys())
        prior = 1.0 / len(self.plan_names)
        for plan in self.plan_names:
            # (plan, index) with index 0 indicates no actions observed yet for that plan
            self.state[(plan, 0)] = prior
        # Parameters for probability model
        self.skip_prob = skip_prob  # probability that a plan action is missed (not observed)
        self.noise_prob = noise_prob  # probability that an observed action is extraneous (not part of the plan)

    def update(self, observation: str) -> Dict[str, float]:
        """
        Incorporate a new observed action into the belief state.
        Returns the updated probability distribution over top-level plans after observing this action.
        """
        new_state: Dict[Tuple[str, int], float] = {}
        # Consider each existing hypothesis state (plan and current position in its sequence)
        for (plan, pos), prev_prob in self.state.items():
            seq = self.plans[plan]
            seq_len = len(seq)
            # If plan is already complete (all actions done) and we still observe more,
            # any new observation must be treated as noise (since plan had no action to produce it).
            if pos >= seq_len:
                new_pos = pos  # remain at end state
                new_prob = prev_prob * self.noise_prob
                new_state[(plan, new_pos)] = new_state.get((plan, new_pos), 0.0) + new_prob
            else:
                # Try to match the observation to the plan's remaining actions at or after the current position
                matched = False
                for j in range(pos, seq_len):
                    if seq[j] == observation:
                        # Found a possible match for this action in the plan sequence at index j
                        matched = True
                        skip_count = j - pos  # number of plan actions skipped (unobserved) before this match
                        # Calculate probability: skip_count actions were not observed, then this action observed
                        new_prob = prev_prob * ((self.skip_prob) ** skip_count)
                        new_pos = j + 1  # advance plan position to just after the matched action
                        new_state[(plan, new_pos)] = new_state.get((plan, new_pos), 0.0) + new_prob
                        # Do not break; continue to consider later occurrences of the same action (if any) for other possible alignments
                if not matched:
                    # If the observed action does not appear in the remaining plan, treat it as a noisy observation (not part of this plan)
                    new_pos = pos  # plan position stays the same
                    new_prob = prev_prob * self.noise_prob
                    new_state[(plan, new_pos)] = new_state.get((plan, new_pos), 0.0) + new_prob
        # Normalize the probabilities for each plan to get a proper distribution
        plan_probs: Dict[str, float] = {}
        for (plan, pos), prob in new_state.items():
            plan_probs[plan] = plan_probs.get(plan, 0.0) + prob
        total = sum(plan_probs.values())
        if total > 0:
            for plan in plan_probs:
                plan_probs[plan] /= total
        else:
            # In case all probabilities are zero (should not happen under normal circumstances), reset to uniform
            num_plans = len(self.plan_names)
            for plan in self.plan_names:
                plan_probs[plan] = 1.0 / num_plans
        # Update the internal state for the next observation step
        self.state = new_state
        return plan_probs


# Prepare the plan library as sequences of primitive action names for each top-level plan
plan_sequences: Dict[str, List[str]] = {
    "SearchMission": ["alert_team", "prepare_gear", "travel", "search_area"],
    "RescueMission": ["alert_team", "prepare_gear", "travel", "search_area", "extricate_victim", "provide_first_aid",
                      "transport_victim"],
    "MedicalAssistance": ["alert_team", "prepare_gear", "travel", "provide_first_aid", "transport_victim"],
    "EvacuateArea": ["alert_team", "prepare_gear", "travel", "search_area", "evacuate"],
    "SupplyMission": ["alert_team", "prepare_gear", "load_supplies", "travel", "deliver_supplies"]
}

# Testing the plan recognition with various observation sequences.
# Each test simulates an incremental observation stream and prints the belief update after each action.

tests = [
    ("Complete SupplyMission sequence (mobilize, load, travel, deliver)",
     ["alert_team", "prepare_gear", "load_supplies", "travel", "deliver_supplies"]),
    ("Complete RescueMission sequence (mobilize, travel, search, extricate, first aid, transport)",
     ["alert_team", "prepare_gear", "travel", "search_area", "extricate_victim", "provide_first_aid",
      "transport_victim"]),
    ("Partial RescueMission observed from the middle (starting at search)",
     ["search_area", "extricate_victim", "provide_first_aid"]),
    ("Ambiguous sequence (first aid and transport only, could be rescue or medical)",
     ["provide_first_aid", "transport_victim"]),
    ("EvacuateArea with a noisy extra action in the middle",
     ["alert_team", "prepare_gear", "travel", "coffee_break", "search_area", "evacuate"])
]

# Run each test scenario
for description, obs_sequence in tests:
    print(f"Test Scenario: {description}")
    recognizer = PlanRecognizer(plan_sequences)  # fresh recognizer with equal priors
    for obs in obs_sequence:
        plan_probs = recognizer.update(obs)
        # Output the probabilities for each plan after this observation
        print(f" After observing '{obs}':")
        for plan in recognizer.plan_names:
            print(f"   {plan}: {plan_probs[plan]:.2f}")
    print()  # blank line between scenarios for readability
