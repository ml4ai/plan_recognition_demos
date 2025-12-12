import unified_planning as up
from unified_planning.shortcuts import *
from unified_planning.model.htn import HierarchicalProblem, Method, Task
from typing import List, Dict, Tuple, Set, Optional, Generator
from collections import Counter
import itertools


###############################################################################
# Helper: Generate all non-empty subsets
###############################################################################
def all_nonempty_subsets(items: List[Tuple[str, str]]) -> Generator[List[Tuple[str, str]], None, None]:
    """
    A helper generator function that yields all non-empty subsets of a given list.
    Each subset is returned as a list (or you may use a tuple).
    For n items, it yields 2^n - 1 subsets.

    Example:
        items = [G1, G2, G3]
        yields => [G1], [G2], [G3], [G1,G2], [G1,G3], [G2,G3], [G1,G2,G3]
    """
    n: int = len(items)
    for r in range(1, n + 1):
        for combo in itertools.combinations(items, r):
            yield list(combo)


###############################################################################
# I. Build the Logistics Domain
###############################################################################
def build_logistics_domain() -> HierarchicalProblem:
    """
    Builds an HTN (Hierarchical Task Network) domain modeling a simplified logistics scenario.

    Domain highlights:
    - Two cities (city1, city2). Each city has one normal location (loc1, loc2) and one airport (airport1, airport2).
    - Vehicles: 2 trucks (truck1, truck2) and 1 airplane, each carrying only 1 package at a time.
    - Four primitive actions: load, unload, move, fly-plane.
    - Compound tasks: c_load, c_unload, c_move, c_fly each referencing the above.
    - Top-level 'transport-package' can handle same-city or cross-city transport.

    Returns:
        HierarchicalProblem: The domain model as an HTN instance.
    """
    pb: HierarchicalProblem = HierarchicalProblem()

    # 1) user types
    Package: UserType = UserType("Package")
    PackageLoc: UserType = UserType("PackageLoc")
    Loc: UserType = UserType("Loc", father=PackageLoc)
    Airport: UserType = UserType("Airport", father=Loc)
    City: UserType = UserType("City")

    Vehicle: UserType = UserType("Vehicle", father=PackageLoc)
    Truck: UserType = UserType("Truck", father=Vehicle)
    Airplane: UserType = UserType("Airplane", father=Vehicle)

    # 2) fluents
    city: Fluent = pb.add_fluent("city", City, of=Loc)
    loc: Fluent = pb.add_fluent("loc", PackageLoc, package=Package)
    at: Fluent = pb.add_fluent("at", PackageLoc, vehicle=Vehicle)
    vehicle_occupied: Fluent = pb.add_fluent(
        "vehicle_occupied",
        BoolType(),
        vehicle=Vehicle,
        default_initial_value=False
    )

    # 3) create objects and set initial states
    city1 = pb.add_object("city1", City)
    loc1 = pb.add_object("loc1", Loc)
    pb.set_initial_value(city(loc1), city1)

    airport1 = pb.add_object("airport1", Airport)
    pb.set_initial_value(city(airport1), city1)

    city2 = pb.add_object("city2", City)
    loc2 = pb.add_object("loc2", Loc)
    pb.set_initial_value(city(loc2), city2)

    airport2 = pb.add_object("airport2", Airport)
    pb.set_initial_value(city(airport2), city2)

    truck1 = pb.add_object("truck1", Truck)
    pb.set_initial_value(at(truck1), loc1)

    truck2 = pb.add_object("truck2", Truck)
    pb.set_initial_value(at(truck2), loc2)

    airplane = pb.add_object("airplane", Airplane)
    pb.set_initial_value(at(airplane), airport2)

    package1 = pb.add_object("package1", Package)
    pb.set_initial_value(loc(package1), airport1)

    package2 = pb.add_object("package2", Package)
    pb.set_initial_value(loc(package2), loc1)

    # 4) define primitive actions
    load_act: InstantaneousAction = InstantaneousAction(
        "load", package=Package, vehicle=Vehicle, l=Loc
    )
    load_act.add_precondition(Equals(at(load_act.vehicle), load_act.l))
    load_act.add_precondition(Equals(loc(load_act.package), load_act.l))
    load_act.add_precondition(Not(vehicle_occupied(load_act.vehicle)))
    load_act.add_effect(loc(load_act.package), load_act.vehicle)
    load_act.add_effect(vehicle_occupied(load_act.vehicle), True)
    pb.add_action(load_act)

    unload_act: InstantaneousAction = InstantaneousAction(
        "unload", package=Package, vehicle=Vehicle, l=Loc
    )
    unload_act.add_precondition(vehicle_occupied(unload_act.vehicle))
    unload_act.add_precondition(Equals(at(unload_act.vehicle), unload_act.l))
    unload_act.add_precondition(Equals(loc(unload_act.package), unload_act.vehicle))
    unload_act.add_effect(loc(unload_act.package), unload_act.l)
    unload_act.add_effect(vehicle_occupied(unload_act.vehicle), False)
    pb.add_action(unload_act)

    move_act: InstantaneousAction = InstantaneousAction(
        "move", truck=Truck, src=Loc, tgt=Loc
    )
    move_act.add_precondition(Equals(at(move_act.truck), move_act.src))
    move_act.add_effect(at(move_act.truck), move_act.tgt)
    pb.add_action(move_act)

    fly_act: InstantaneousAction = InstantaneousAction(
        "fly-plane", plane=Airplane, src=Airport, tgt=Airport
    )
    fly_act.add_precondition(Equals(at(fly_act.plane), fly_act.src))
    fly_act.add_effect(at(fly_act.plane), fly_act.tgt)
    pb.add_action(fly_act)

    # 5) define compound tasks
    c_load = pb.add_task("c_load", package=Package, vehicle=Vehicle, l=Loc)
    c_unload = pb.add_task("c_unload", package=Package, vehicle=Vehicle, l=Loc)
    c_move = pb.add_task("c_move", truck=Truck, src=Loc, tgt=Loc)
    c_fly = pb.add_task("c_fly", plane=Airplane, src=Airport, tgt=Airport)

    # c_load -> load
    m_c_load_orig = Method("m_c_load_original", package=Package, vehicle=Vehicle, l=Loc)
    m_c_load_orig.set_task(c_load,
                           m_c_load_orig.parameter("package"),
                           m_c_load_orig.parameter("vehicle"),
                           m_c_load_orig.parameter("l"))
    m_c_load_orig.add_subtask(load_act,
                              m_c_load_orig.parameter("package"),
                              m_c_load_orig.parameter("vehicle"),
                              m_c_load_orig.parameter("l"))
    pb.add_method(m_c_load_orig)

    # c_unload -> unload
    m_c_unload_orig = Method("m_c_unload_original", package=Package, vehicle=Vehicle, l=Loc)
    m_c_unload_orig.set_task(c_unload,
                             m_c_unload_orig.parameter("package"),
                             m_c_unload_orig.parameter("vehicle"),
                             m_c_unload_orig.parameter("l"))
    m_c_unload_orig.add_subtask(unload_act,
                                m_c_unload_orig.parameter("package"),
                                m_c_unload_orig.parameter("vehicle"),
                                m_c_unload_orig.parameter("l"))
    pb.add_method(m_c_unload_orig)

    # c_move -> move
    m_c_move_orig = Method("m_c_move_original", truck=Truck, src=Loc, tgt=Loc)
    m_c_move_orig.set_task(c_move,
                           m_c_move_orig.parameter("truck"),
                           m_c_move_orig.parameter("src"),
                           m_c_move_orig.parameter("tgt"))
    m_c_move_orig.add_subtask(move_act,
                              m_c_move_orig.parameter("truck"),
                              m_c_move_orig.parameter("src"),
                              m_c_move_orig.parameter("tgt"))
    pb.add_method(m_c_move_orig)

    # c_fly -> fly-plane
    m_c_fly_orig = Method("m_c_fly_original", plane=Airplane, src=Airport, tgt=Airport)
    m_c_fly_orig.set_task(c_fly,
                          m_c_fly_orig.parameter("plane"),
                          m_c_fly_orig.parameter("src"),
                          m_c_fly_orig.parameter("tgt"))
    m_c_fly_orig.add_subtask(fly_act,
                             m_c_fly_orig.parameter("plane"),
                             m_c_fly_orig.parameter("src"),
                             m_c_fly_orig.parameter("tgt"))
    pb.add_method(m_c_fly_orig)

    # 6) define top-level => transport-package
    transport_package = pb.add_task("transport-package", package=Package, destination=PackageLoc)

    # same-city
    m_tpkg_sc = Method("transport-package-same-city", package=Package, origin=Loc, dest=Loc)
    m_tpkg_sc.set_task(transport_package,
                       m_tpkg_sc.parameter("package"),
                       m_tpkg_sc.parameter("dest"))
    m_tpkg_sc.add_precondition(
        Equals(loc(m_tpkg_sc.parameter("package")),
               m_tpkg_sc.parameter("origin")))
    m_tpkg_sc.add_precondition(
        Equals(city(m_tpkg_sc.parameter("origin")),
               city(m_tpkg_sc.parameter("dest")))
    )

    transport_in_city = pb.add_task("transport-in-city", package=Package, destination=Loc)

    # no-op
    m_tc_noop = Method("transport-in-city-noop", package=Package, to=Loc)
    m_tc_noop.set_task(transport_in_city,
                       m_tc_noop.parameter("package"),
                       m_tc_noop.parameter("to"))
    m_tc_noop.add_precondition(
        Equals(loc(m_tc_noop.parameter("package")),
               m_tc_noop.parameter("to"))
    )
    pb.add_method(m_tc_noop)

    # truck-based approach
    m_tc_truck = Method("transport-in-city-truck", package=Package, orig=Loc, to=Loc, truck=Truck)
    m_tc_truck.set_task(transport_in_city,
                        m_tc_truck.parameter("package"),
                        m_tc_truck.parameter("to"))
    m_tc_truck.add_precondition(
        Equals(loc(m_tc_truck.parameter("package")),
               m_tc_truck.parameter("orig"))
    )
    m_tc_truck.add_precondition(
        Not(Equals(m_tc_truck.parameter("orig"),
                   m_tc_truck.parameter("to")))
    )
    bring_truck = pb.add_task("bring-truck", truck=Truck, destination=Loc)

    m_bt_noop = Method("bring-truck-noop", truck=Truck, dest=Loc)
    m_bt_noop.set_task(bring_truck,
                       m_bt_noop.parameter("truck"),
                       m_bt_noop.parameter("dest"))
    m_bt_noop.add_precondition(
        Equals(at(m_bt_noop.parameter("truck")),
               m_bt_noop.parameter("dest"))
    )
    pb.add_method(m_bt_noop)

    m_bt_move = Method("bring-truck-move", truck=Truck, orig=Loc, dest=Loc)
    m_bt_move.set_task(bring_truck,
                       m_bt_move.parameter("truck"),
                       m_bt_move.parameter("dest"))
    m_bt_move.add_precondition(
        Equals(at(m_bt_move.parameter("truck")),
               m_bt_move.parameter("orig"))
    )
    m_bt_move.add_precondition(
        Not(Equals(m_bt_move.parameter("orig"),
                   m_bt_move.parameter("dest")))
    )
    st_bring_move = m_bt_move.add_subtask(pb.get_task("c_move"),
                                          m_bt_move.parameter("truck"),
                                          m_bt_move.parameter("orig"),
                                          m_bt_move.parameter("dest"))
    pb.add_method(m_bt_move)

    st1 = m_tc_truck.add_subtask(bring_truck,
                                 m_tc_truck.parameter("truck"),
                                 m_tc_truck.parameter("orig"))
    st2 = m_tc_truck.add_subtask(pb.get_task("c_load"),
                                 m_tc_truck.parameter("package"),
                                 m_tc_truck.parameter("truck"),
                                 m_tc_truck.parameter("orig"))
    st3 = m_tc_truck.add_subtask(bring_truck,
                                 m_tc_truck.parameter("truck"),
                                 m_tc_truck.parameter("to"))
    st4 = m_tc_truck.add_subtask(pb.get_task("c_unload"),
                                 m_tc_truck.parameter("package"),
                                 m_tc_truck.parameter("truck"),
                                 m_tc_truck.parameter("to"))
    m_tc_truck.set_ordered(st1, st2, st3, st4)
    pb.add_method(m_tc_truck)

    sub_sc = m_tpkg_sc.add_subtask(transport_in_city,
                                   m_tpkg_sc.parameter("package"),
                                   m_tpkg_sc.parameter("dest"))
    m_tpkg_sc.set_ordered(sub_sc)
    pb.add_method(m_tpkg_sc)

    # different-cities => transport-between-cities
    m_tpkg_dc = Method("transport-package-different-cities", package=Package, origin=Loc, dest=Loc)
    m_tpkg_dc.set_task(transport_package,
                       m_tpkg_dc.parameter("package"),
                       m_tpkg_dc.parameter("dest"))
    m_tpkg_dc.add_precondition(
        Equals(loc(m_tpkg_dc.parameter("package")),
               m_tpkg_dc.parameter("origin"))
    )
    m_tpkg_dc.add_precondition(
        Not(Equals(city(m_tpkg_dc.parameter("origin")),
                   city(m_tpkg_dc.parameter("dest"))))
    )

    transport_between_cities = pb.add_task("transport-between-cities",
                                           package=Package,
                                           destination=Loc)
    m_tbc_noop = Method("transport-between-cities-noop", package=Package, dest=Loc)
    m_tbc_noop.set_task(transport_between_cities,
                        m_tbc_noop.parameter("package"),
                        m_tbc_noop.parameter("dest"))
    m_tbc_noop.add_precondition(
        Equals(loc(m_tbc_noop.parameter("package")),
               m_tbc_noop.parameter("dest"))
    )
    pb.add_method(m_tbc_noop)

    m_tbc_full = Method("transport-between-cities-full",
                        package=Package, origin=Loc, dest=Loc,
                        plane=Airplane, origin_airport=Airport, dest_airport=Airport)
    m_tbc_full.set_task(transport_between_cities,
                        m_tbc_full.parameter("package"),
                        m_tbc_full.parameter("dest"))
    m_tbc_full.add_precondition(
        Equals(loc(m_tbc_full.parameter("package")),
               m_tbc_full.parameter("origin"))
    )
    m_tbc_full.add_precondition(
        Not(Equals(city(m_tbc_full.parameter("origin")),
                   city(m_tbc_full.parameter("dest"))))
    )
    transport_in_city_2 = pb.get_task("transport-in-city")

    stt1 = m_tbc_full.add_subtask(transport_in_city_2,
                                  m_tbc_full.parameter("package"),
                                  m_tbc_full.parameter("origin_airport"))
    bring_airplane = pb.add_task("bring-airplane", plane=Airplane, destination=Airport)

    m_ba_noop = Method("bring-airplane-noop", plane=Airplane, dest=Airport)
    m_ba_noop.set_task(bring_airplane,
                       m_ba_noop.parameter("plane"),
                       m_ba_noop.parameter("dest"))
    m_ba_noop.add_precondition(
        Equals(at(m_ba_noop.parameter("plane")),
               m_ba_noop.parameter("dest"))
    )
    pb.add_method(m_ba_noop)

    m_ba_fly = Method("bring-airplane-fly", plane=Airplane, orig=Airport, dest=Airport)
    m_ba_fly.set_task(bring_airplane,
                      m_ba_fly.parameter("plane"),
                      m_ba_fly.parameter("dest"))
    m_ba_fly.add_precondition(
        Equals(at(m_ba_fly.parameter("plane")),
               m_ba_fly.parameter("orig"))
    )
    m_ba_fly.add_precondition(
        Not(Equals(m_ba_fly.parameter("orig"),
                   m_ba_fly.parameter("dest")))
    )
    st_ba_fly = m_ba_fly.add_subtask(pb.get_task("c_fly"),
                                     m_ba_fly.parameter("plane"),
                                     m_ba_fly.parameter("orig"),
                                     m_ba_fly.parameter("dest"))
    pb.add_method(m_ba_fly)

    stt2 = m_tbc_full.add_subtask(bring_airplane,
                                  m_tbc_full.parameter("plane"),
                                  m_tbc_full.parameter("origin_airport"))
    stt3 = m_tbc_full.add_subtask(pb.get_task("c_load"),
                                  m_tbc_full.parameter("package"),
                                  m_tbc_full.parameter("plane"),
                                  m_tbc_full.parameter("origin_airport"))
    stt4 = m_tbc_full.add_subtask(pb.get_task("c_fly"),
                                  m_tbc_full.parameter("plane"),
                                  m_tbc_full.parameter("origin_airport"),
                                  m_tbc_full.parameter("dest_airport"))
    stt5 = m_tbc_full.add_subtask(pb.get_task("c_unload"),
                                  m_tbc_full.parameter("package"),
                                  m_tbc_full.parameter("plane"),
                                  m_tbc_full.parameter("dest_airport"))
    stt6 = m_tbc_full.add_subtask(transport_in_city_2,
                                  m_tbc_full.parameter("package"),
                                  m_tbc_full.parameter("dest"))
    m_tbc_full.set_ordered(stt1, stt2, stt3, stt4, stt5, stt6)
    pb.add_method(m_tbc_full)

    m_tpkg_dc.add_subtask(transport_between_cities,
                          m_tpkg_dc.parameter("package"),
                          m_tpkg_dc.parameter("dest"))
    pb.add_method(m_tpkg_dc)

    return pb


###############################################################################
# II. Add prefix forcing (no subtask_by_task usage)
###############################################################################
def add_prefix_forcing(
    pb: HierarchicalProblem,
    prefix_actions: List[Tuple[str, Dict[str, str]]]
) -> None:
    """
    Insert the prefix (observed actions) into the domain problem by:
      - Creating booleans l0..lN,
      - For each prefix action, build an action with typed parameters
      - All normal domain actions require lN => they occur after prefix
      - Insert final "tG" action, also requiring lN => plan ends

    Replaces "tn.subtasks_by_task()" usage with manual dictionary lookups.
    """
    N = len(prefix_actions)
    bools: List[Fluent] = []
    for i in range(N + 1):
        bf = pb.add_fluent(f"l{i}", BoolType(), default_initial_value=False)
        bools.append(bf)
    pb.set_initial_value(bools[0], True)

    # domain actions => require lN
    all_act_names = [a.name for a in pb.actions]
    for act in pb.actions:
        if act.name != "tG" and "_prefix_" not in act.name:
            act.add_precondition(bools[N])

    # final action tG => requires lN
    tG_act = InstantaneousAction("tG")
    tG_act.add_precondition(bools[N])
    pb.add_action(tG_act)

    tG_task = pb.add_task("tG_task")
    m_tg = Method("m_tg")
    m_tg.set_task(tG_task)
    m_tg.add_subtask(tG_act)
    pb.add_method(m_tg)

    # unify with c_* tasks
    c_move = pb.get_task("c_move")
    c_load = pb.get_task("c_load")
    c_unload = pb.get_task("c_unload")
    c_fly = pb.get_task("c_fly")

    param_type_map: Dict[str, up.model.types.Type] = {
        "package": pb.user_type("Package"),
        "vehicle": pb.user_type("Vehicle"),
        "truck": pb.user_type("Truck"),
        "plane": pb.user_type("Airplane"),
        "src": pb.user_type("Loc"),
        "tgt": pb.user_type("Loc"),
        "l": pb.user_type("Loc"),
    }

    at_ = pb.fluent("at")
    loc_f = pb.fluent("loc")
    v_occ = pb.fluent("vehicle_occupied")

    for i, (orig_name, param_dict) in enumerate(prefix_actions):
        typed_params: Dict[str, up.model.types.Type] = {}
        for k in param_dict.keys():
            typed_params[k] = param_type_map[k]

        unique_name = f"{orig_name}_prefix_{i}"
        prefix_act = InstantaneousAction(unique_name, **typed_params)

        # set pre/effects for prefix booleans
        in_bool = bools[i]
        out_bool = bools[i + 1]
        prefix_act.add_precondition(in_bool)
        prefix_act.add_effect(in_bool, False)
        prefix_act.add_effect(out_bool, True)

        # replicate domain logic
        if orig_name == "move":
            prefix_act.add_precondition(Equals(at_(prefix_act.parameter("truck")),
                                               prefix_act.parameter("src")))
            prefix_act.add_effect(at_(prefix_act.parameter("truck")),
                                  prefix_act.parameter("tgt"))
        elif orig_name == "load":
            prefix_act.add_precondition(Equals(at_(prefix_act.parameter("vehicle")),
                                               prefix_act.parameter("l")))
            prefix_act.add_precondition(Equals(loc_f(prefix_act.parameter("package")),
                                               prefix_act.parameter("l")))
            prefix_act.add_precondition(Not(v_occ(prefix_act.parameter("vehicle"))))
            prefix_act.add_effect(loc_f(prefix_act.parameter("package")),
                                  prefix_act.parameter("vehicle"))
            prefix_act.add_effect(v_occ(prefix_act.parameter("vehicle")), True)
        elif orig_name == "unload":
            prefix_act.add_precondition(Equals(at_(prefix_act.parameter("vehicle")),
                                               prefix_act.parameter("l")))
            prefix_act.add_precondition(Equals(loc_f(prefix_act.parameter("package")),
                                               prefix_act.parameter("vehicle")))
            prefix_act.add_precondition(v_occ(prefix_act.parameter("vehicle")))
            prefix_act.add_effect(loc_f(prefix_act.parameter("package")),
                                  prefix_act.parameter("l"))
            prefix_act.add_effect(v_occ(prefix_act.parameter("vehicle")), False)
        elif orig_name == "fly-plane":
            prefix_act.add_precondition(Equals(at_(prefix_act.parameter("plane")),
                                               prefix_act.parameter("src")))
            prefix_act.add_effect(at_(prefix_act.parameter("plane")),
                                  prefix_act.parameter("tgt"))

        pb.add_action(prefix_act)

        # unify prefix action with relevant c_* task
        mm_name = f"m_prefix_{orig_name}_{i}"
        if orig_name == "move":
            mm = Method(mm_name, truck=pb.user_type("Truck"),
                        src=pb.user_type("Loc"), tgt=pb.user_type("Loc"))
            mm.set_task(c_move, mm.parameter("truck"), mm.parameter("src"), mm.parameter("tgt"))
            mm.add_subtask(prefix_act, mm.parameter("truck"),
                           mm.parameter("src"),
                           mm.parameter("tgt"))
            pb.add_method(mm)
        elif orig_name == "load":
            mm = Method(mm_name, package=pb.user_type("Package"),
                        vehicle=pb.user_type("Vehicle"), l=pb.user_type("Loc"))
            mm.set_task(c_load, mm.parameter("package"),
                        mm.parameter("vehicle"),
                        mm.parameter("l"))
            mm.add_subtask(prefix_act, mm.parameter("package"),
                           mm.parameter("vehicle"),
                           mm.parameter("l"))
            pb.add_method(mm)
        elif orig_name == "unload":
            mm = Method(mm_name, package=pb.user_type("Package"),
                        vehicle=pb.user_type("Vehicle"), l=pb.user_type("Loc"))
            mm.set_task(c_unload, mm.parameter("package"),
                        mm.parameter("vehicle"),
                        mm.parameter("l"))
            mm.add_subtask(prefix_act, mm.parameter("package"),
                           mm.parameter("vehicle"),
                           mm.parameter("l"))
            pb.add_method(mm)
        elif orig_name == "fly-plane":
            mm = Method(mm_name, plane=pb.user_type("Airplane"),
                        src=pb.user_type("Airport"),
                        tgt=pb.user_type("Airport"))
            mm.set_task(c_fly, mm.parameter("plane"),
                        mm.parameter("src"),
                        mm.parameter("tgt"))
            mm.add_subtask(prefix_act, mm.parameter("plane"),
                           mm.parameter("src"),
                           mm.parameter("tgt"))
            pb.add_method(mm)

    # fix top-level => we only need tG_task to appear eventually
    tn = pb.task_network
    # we add subtask tG_task, if not already
    # (some older versions do not do so automatically)
    if "finalDummy" not in tn.subtasks:
        st_tg_id = tn.add_subtask(tG_task, ident="finalDummy")
    # We do not explicitly order prefix subtasks at the TN level,
    # because we rely on the booleans forcing them in sequence.


###############################################################################
# III. Feasibility-based plan recognition
###############################################################################
def solve_feasibility_based_recognition(
    prefix_actions: List[Tuple[str, Dict[str, str]]],
    candidate_goals: List[Tuple[str, str]]
) -> None:
    """
    Redesign of plan recognition logic:
      1) Build domain, forcibly insert prefix actions (via booleans).
      2) For each non-empty subset S of candidate_goals:
         - Clone domain
         - Add a single top-level method for S
         - Attempt to solve
         - If feasible => mark S as feasible
      3) Output single-goal distribution = freq(g)/|feasible_subsets|.

    This ensures if prefix is truly consistent with a particular goal, that goal
    will appear in many feasible subsets or be in the only feasible subset => get high probability.
    """

    # 1) build domain
    domain_pb: HierarchicalProblem = build_logistics_domain()
    # 2) forcibly insert prefix
    add_prefix_forcing(domain_pb, prefix_actions)

    # build all subsets
    subsets: List[List[Tuple[str, str]]] = list(all_nonempty_subsets(candidate_goals))
    feasible_subsets: List[List[Tuple[str, str]]] = []

    # for each subset => add top-level method => attempt solve
    for idx, sb_goals in enumerate(subsets, start=1):
        method_name = f"m_tI_sub{idx}"
        pb_copy: HierarchicalProblem = domain_pb.clone()

        # add top-level task tI
        tI = pb_copy.add_task("tI")
        transport_package = pb_copy.get_task("transport-package")

        m_sub = Method(method_name)
        m_sub.set_task(tI)
        prev_st = None
        for (pkg, dst) in sb_goals:
            pkg_obj = pb_copy.object(pkg)
            dst_obj = pb_copy.object(dst)
            st_ = m_sub.add_subtask(transport_package, pkg_obj, dst_obj)
            if prev_st is not None:
                m_sub.set_ordered(prev_st, st_)
            prev_st = st_
        pb_copy.add_method(m_sub)

        # remove any other "m_tI_subX"
        for mm in list(pb_copy.methods):
            if mm.name.startswith("m_tI_sub") and mm.name != method_name:
                pb_copy.methods.remove(mm)

        # we set tI -> tG_task in the copy's task network
        tG_task = pb_copy.get_task("tG_task")
        tn = pb_copy.task_network
        # add subtask => tI
        st_tI_id = tn.add_subtask(tI, ident="selectGoalSubset")

        # find or add subtask => tG_task
        st_tG_id: Optional[str] = None
        # manually check tn.subtasks since there's no subtask_by_task
        for st_ident, st_node in tn.subtasks.items():
            if st_node.task == tG_task:
                st_tG_id = st_ident
                break
        if st_tG_id is None:
            st_tG_id = tn.add_subtask(tG_task, ident="finalDummy")

        tn.set_ordered(st_tI_id, st_tG_id)

        with OneshotPlanner(problem_kind=pb_copy.kind) as planner:
            result = planner.solve(pb_copy)
            if result.plan is not None:
                feasible_subsets.append(sb_goals)

    if len(feasible_subsets) == 0:
        print("No recognized subset of goals => either unsolvable or prefix is incompatible.")
        return

    freq_single_goal: Counter = Counter()
    for sb in feasible_subsets:
        for g in sb:
            freq_single_goal[g] += 1

    total_feasible = len(feasible_subsets)
    print(f"\nTotal feasible subsets: {total_feasible}")
    print("=== Single-goal distribution (feasibility-based) ===")
    for g in candidate_goals:
        c = freq_single_goal[g]
        p = c / total_feasible
        print(f"Goal {g}: freq={c}, prob={p:.3f}")
    print("=== End of single-goal enumeration ===\n")


###############################################################################
# DEMO
###############################################################################
if __name__ == "__main__":
    candidate_goals: List[Tuple[str, str]] = [
        ("package1", "loc2"),
        ("package2", "loc2"),
        ("package1", "airport2"),
        ("package2", "loc1"),
        ("package1", "loc1"),
    ]

    # Test #1
    prefix_1: List[Tuple[str, Dict[str, str]]] = [
        ("move", {"truck": "truck1", "src": "loc1", "tgt": "airport1"}),
        ("load", {"package": "package1", "vehicle": "truck1", "l": "airport1"}),
    ]
    print("=== Test #1 (Feasibility-based) ===")
    print(f"Observed prefix: {prefix_1}")
    solve_feasibility_based_recognition(prefix_1, candidate_goals)

    # Test #2
    prefix_2: List[Tuple[str, Dict[str, str]]] = [
        ("move", {"truck": "truck1", "src": "loc1", "tgt": "airport1"}),
        ("load", {"package": "package1", "vehicle": "truck1", "l": "airport1"}),
        ("move", {"truck": "truck1", "src": "airport1", "tgt": "loc1"}),
        ("unload", {"package": "package1", "vehicle": "truck1", "l": "loc1"}),
    ]
    print("=== Test #2 (Feasibility-based) ===")
    print(f"Observed prefix: {prefix_2}")
    solve_feasibility_based_recognition(prefix_2, candidate_goals)

    # Test #3
    prefix_3: List[Tuple[str, Dict[str, str]]] = [
        ("fly-plane", {"plane": "airplane", "src": "airport2", "tgt": "airport1"}),
        ("load", {"package": "package2", "vehicle": "airplane", "l": "airport1"}),
        ("fly-plane", {"plane": "airplane", "src": "airport1", "tgt": "airport2"}),
    ]
    print("=== Test #3 (Feasibility-based) ===")
    print(f"Observed prefix: {prefix_3}")
    solve_feasibility_based_recognition(prefix_3, candidate_goals)

    # Test #4
    prefix_4: List[Tuple[str, Dict[str, str]]] = [
        ("move",   {"truck": "truck1", "src": "loc1",     "tgt": "airport1"}),
        ("load",   {"package": "package1", "vehicle": "truck1",    "l": "airport1"}),
        ("move",   {"truck": "truck1", "src": "airport1", "tgt": "loc1"}),
        ("unload", {"package": "package1", "vehicle": "truck1",    "l": "loc1"}),
    ]
    print("=== Test #4 (Feasibility-based) ===")
    print(f"Observed prefix: {prefix_4}")
    solve_feasibility_based_recognition(prefix_4, candidate_goals)
