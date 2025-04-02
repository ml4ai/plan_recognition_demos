import unified_planning as up
from unified_planning.shortcuts import *
from unified_planning.model.htn import HierarchicalProblem, Method, Task
from typing import List, Dict, Tuple
from collections import Counter


###############################################################################
# I. Build the Logistics Domain
###############################################################################
def build_logistics_domain() -> HierarchicalProblem:
    """
    Builds an HTN (Hierarchical Task Network) domain modeling a simplified logistics scenario.

    Key domain characteristics:
      - Two cities, each with a location and an airport (city1 => loc1, airport1; city2 => loc2, airport2).
      - Two trucks (truck1, truck2) and an airplane, all subject to occupant constraints:
        A vehicle can only load or unload if it is at the same location as the package,
        and can only carry one package at a time (tracked by 'vehicle_occupied').
      - 'move' action originally restricted to same-city transport, but we removed the city(...) precondition
        so that trucks can travel across different cities in this example.
      - 'fly-plane' action for crossing airports.

    The domain includes:
      - Primitive actions: load, unload, move, fly-plane.
      - Compound tasks for each action: c_load, c_unload, c_move, c_fly.
        Each 'c_xyz' is expanded by a method referencing the corresponding primitive action.
      - Higher-level tasks for transporting a package within or between cities.
      - A top-level 'transport-package(package, destination)' task that delegates to either
        'transport-in-city' or 'transport-between-cities'.

    Returns:
        HierarchicalProblem: A fully specified HTN domain with occupant constraints.
    """
    pb: HierarchicalProblem = HierarchicalProblem()

    # 1) Define user types
    Package: UserType = UserType("Package")
    PackageLoc: UserType = UserType("PackageLoc")
    Loc: UserType = UserType("Loc", father=PackageLoc)
    Airport: UserType = UserType("Airport", father=Loc)
    City: UserType = UserType("City")

    Vehicle: UserType = UserType("Vehicle", father=PackageLoc)
    Truck: UserType = UserType("Truck", father=Vehicle)
    Airplane: UserType = UserType("Airplane", father=Vehicle)

    # 2) Define fluents
    # city(l) => the City object for a given Loc/Airport
    city: Fluent = pb.add_fluent("city", City, of=Loc)
    # loc(p)  => the current location (or container) of a package p
    loc: Fluent = pb.add_fluent("loc", PackageLoc, package=Package)
    # at(v)   => the current location of a vehicle v
    at: Fluent = pb.add_fluent("at", PackageLoc, vehicle=Vehicle)
    # occupant constraint => vehicle_occupied(vehicle): bool
    # indicates if the vehicle is currently carrying a package
    vehicle_occupied: Fluent = pb.add_fluent("vehicle_occupied", BoolType(),
                                             vehicle=Vehicle,
                                             default_initial_value=False)

    # 3) Create objects + initial states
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

    # 4) Primitive actions
    load_act: InstantaneousAction = InstantaneousAction("load", package=Package, vehicle=Vehicle, l=Loc)
    load_act.add_precondition(Equals(at(load_act.vehicle), load_act.l))
    load_act.add_precondition(Equals(loc(load_act.package), load_act.l))
    load_act.add_precondition(Not(vehicle_occupied(load_act.vehicle)))
    load_act.add_effect(loc(load_act.package), load_act.vehicle)
    load_act.add_effect(vehicle_occupied(load_act.vehicle), True)
    pb.add_action(load_act)

    unload_act: InstantaneousAction = InstantaneousAction("unload", package=Package, vehicle=Vehicle, l=Loc)
    unload_act.add_precondition(vehicle_occupied(unload_act.vehicle))
    unload_act.add_precondition(Equals(at(unload_act.vehicle), unload_act.l))
    unload_act.add_precondition(Equals(loc(unload_act.package), unload_act.vehicle))
    unload_act.add_effect(loc(unload_act.package), unload_act.l)
    unload_act.add_effect(vehicle_occupied(unload_act.vehicle), False)
    pb.add_action(unload_act)

    move_act: InstantaneousAction = InstantaneousAction("move", truck=Truck, src=Loc, tgt=Loc)
    # remove city(...) check => we allow cross-city truck movement
    move_act.add_precondition(Equals(at(move_act.truck), move_act.src))
    move_act.add_effect(at(move_act.truck), move_act.tgt)
    pb.add_action(move_act)

    fly_act: InstantaneousAction = InstantaneousAction("fly-plane", plane=Airplane, src=Airport, tgt=Airport)
    fly_act.add_precondition(Equals(at(fly_act.plane), fly_act.src))
    fly_act.add_effect(at(fly_act.plane), fly_act.tgt)
    pb.add_action(fly_act)

    # 5) Compound tasks (c_load, c_unload, c_move, c_fly) referencing the above actions
    c_load = pb.add_task("c_load", package=Package, vehicle=Vehicle, l=Loc)
    c_unload = pb.add_task("c_unload", package=Package, vehicle=Vehicle, l=Loc)
    c_move = pb.add_task("c_move", truck=Truck, src=Loc, tgt=Loc)
    c_fly = pb.add_task("c_fly", plane=Airplane, src=Airport, tgt=Airport)

    # c_load -> load
    m_c_load_orig = Method("m_c_load_original", package=Package, vehicle=Vehicle, l=Loc)
    m_c_load_orig.set_task(c_load, m_c_load_orig.parameter("package"),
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

    # 6) Domain-level expansions => transport-package
    transport_package = pb.add_task("transport-package", package=Package, destination=PackageLoc)

    # a) same-city
    m_tpkg_sc = Method("transport-package-same-city",
                       package=Package, origin=Loc, dest=Loc)
    m_tpkg_sc.set_task(transport_package,
                       m_tpkg_sc.parameter("package"),
                       m_tpkg_sc.parameter("dest"))
    m_tpkg_sc.add_precondition(Equals(loc(m_tpkg_sc.parameter("package")),
                                      m_tpkg_sc.parameter("origin")))
    m_tpkg_sc.add_precondition(Equals(city(m_tpkg_sc.parameter("origin")),
                                      city(m_tpkg_sc.parameter("dest"))))

    transport_in_city = pb.add_task("transport-in-city", package=Package, destination=Loc)
    # expansions for 'transport-in-city' => (1) no-op
    m_tc_noop = Method("transport-in-city-noop", package=Package, to=Loc)
    m_tc_noop.set_task(transport_in_city,
                       m_tc_noop.parameter("package"),
                       m_tc_noop.parameter("to"))
    m_tc_noop.add_precondition(Equals(loc(m_tc_noop.parameter("package")),
                                      m_tc_noop.parameter("to")))
    pb.add_method(m_tc_noop)

    # expansions for 'transport-in-city' => (2) truck-based approach
    m_tc_truck = Method("transport-in-city-truck",
                        package=Package, orig=Loc, to=Loc, truck=Truck)
    m_tc_truck.set_task(transport_in_city,
                        m_tc_truck.parameter("package"),
                        m_tc_truck.parameter("to"))
    m_tc_truck.add_precondition(Equals(loc(m_tc_truck.parameter("package")),
                                       m_tc_truck.parameter("orig")))
    m_tc_truck.add_precondition(Not(Equals(m_tc_truck.parameter("orig"),
                                           m_tc_truck.parameter("to"))))
    # bring-truck expansions
    bring_truck = pb.add_task("bring-truck", truck=Truck, destination=Loc)
    m_bt_noop = Method("bring-truck-noop", truck=Truck, dest=Loc)
    m_bt_noop.set_task(bring_truck, m_bt_noop.parameter("truck"), m_bt_noop.parameter("dest"))
    m_bt_noop.add_precondition(Equals(at(m_bt_noop.parameter("truck")),
                                      m_bt_noop.parameter("dest")))
    pb.add_method(m_bt_noop)

    m_bt_move = Method("bring-truck-move", truck=Truck, orig=Loc, dest=Loc)
    m_bt_move.set_task(bring_truck,
                       m_bt_move.parameter("truck"),
                       m_bt_move.parameter("dest"))
    m_bt_move.add_precondition(Equals(at(m_bt_move.parameter("truck")),
                                      m_bt_move.parameter("orig")))
    m_bt_move.add_precondition(Not(Equals(m_bt_move.parameter("orig"),
                                          m_bt_move.parameter("dest"))))
    st_bring_move = m_bt_move.add_subtask(pb.get_task("c_move"),
                                          m_bt_move.parameter("truck"),
                                          m_bt_move.parameter("orig"),
                                          m_bt_move.parameter("dest"))
    pb.add_method(m_bt_move)

    # Then load+unload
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

    # b) different-cities => transport-between-cities
    m_tpkg_dc = Method("transport-package-different-cities", package=Package, origin=Loc, dest=Loc)
    m_tpkg_dc.set_task(transport_package,
                       m_tpkg_dc.parameter("package"),
                       m_tpkg_dc.parameter("dest"))
    m_tpkg_dc.add_precondition(Equals(loc(m_tpkg_dc.parameter("package")),
                                      m_tpkg_dc.parameter("origin")))
    m_tpkg_dc.add_precondition(Not(Equals(city(m_tpkg_dc.parameter("origin")),
                                          city(m_tpkg_dc.parameter("dest")))))

    transport_between_cities = pb.add_task("transport-between-cities",
                                           package=Package,
                                           destination=Loc)
    m_tbc_noop = Method("transport-between-cities-noop",
                        package=Package, dest=Loc)
    m_tbc_noop.set_task(transport_between_cities,
                        m_tbc_noop.parameter("package"),
                        m_tbc_noop.parameter("dest"))
    m_tbc_noop.add_precondition(Equals(loc(m_tbc_noop.parameter("package")),
                                       m_tbc_noop.parameter("dest")))
    pb.add_method(m_tbc_noop)

    m_tbc_full = Method("transport-between-cities-full",
                        package=Package, origin=Loc, dest=Loc,
                        plane=Airplane, origin_airport=Airport, dest_airport=Airport)
    m_tbc_full.set_task(transport_between_cities,
                        m_tbc_full.parameter("package"),
                        m_tbc_full.parameter("dest"))
    m_tbc_full.add_precondition(Equals(loc(m_tbc_full.parameter("package")),
                                       m_tbc_full.parameter("origin")))
    m_tbc_full.add_precondition(Not(Equals(city(m_tbc_full.parameter("origin")),
                                           city(m_tbc_full.parameter("dest")))))
    # plane-based expansions => c_fly + load/unload
    transport_in_city_2 = pb.get_task("transport-in-city")
    stt1 = m_tbc_full.add_subtask(transport_in_city_2,
                                  m_tbc_full.parameter("package"),
                                  m_tbc_full.parameter("origin_airport"))

    bring_airplane = pb.add_task("bring-airplane", plane=Airplane, destination=Airport)
    m_ba_noop = Method("bring-airplane-noop", plane=Airplane, dest=Airport)
    m_ba_noop.set_task(bring_airplane, m_ba_noop.parameter("plane"), m_ba_noop.parameter("dest"))
    m_ba_noop.add_precondition(Equals(at(m_ba_noop.parameter("plane")),
                                      m_ba_noop.parameter("dest")))
    pb.add_method(m_ba_noop)

    m_ba_fly = Method("bring-airplane-fly", plane=Airplane, orig=Airport, dest=Airport)
    m_ba_fly.set_task(bring_airplane, m_ba_fly.parameter("plane"), m_ba_fly.parameter("dest"))
    m_ba_fly.add_precondition(Equals(at(m_ba_fly.parameter("plane")),
                                     m_ba_fly.parameter("orig")))
    m_ba_fly.add_precondition(Not(Equals(m_ba_fly.parameter("orig"),
                                         m_ba_fly.parameter("dest"))))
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
# II. Two-step PGR transformation
###############################################################################
def add_pgr_transformation(
        pb: HierarchicalProblem,
        prefix_actions: List[Tuple[str, Dict[str, str]]],
        candidate_goals: List[Tuple[str, str]]
) -> None:
    """
    1) Introduce a new top-level task 'tI' => multiple candidate goals (G1..Gn).
    2) Force an observed prefix of primitive actions by:
       - creating booleans l0..lN
       - for each prefix action 'a', rename it => 'a_prefix_i' with updated pre/effects referencing li-1, li
       - unify each 'a_prefix_i' with existing c_* tasks, so the planner can pick them
         in place of normal actions for the initial steps
       - block all normal domain actions until lN is True (i.e. after prefix done).
    3) Insert a final 'tG' that also requires lN => ensures plan ends after prefix.

    Args:
        pb: The hierarchical domain problem
        prefix_actions: e.g. [("move", {...}), ("load", {...}), ...]
        candidate_goals: e.g. [("package1","loc2"), ("package2","airport2"), ...]
    """
    # (A) tI => multiple goals
    tI: Task = pb.add_task("tI")
    transport_package: Task = pb.get_task("transport-package")

    for idx, (pkg_name, dst_name) in enumerate(candidate_goals, start=1):
        method_name = f"m_tI_G{idx}"
        m_goal = Method(method_name)
        m_goal.set_task(tI)
        pkg_obj = pb.object(pkg_name)
        dst_obj = pb.object(dst_name)
        # single subtask => transport-package(pkg_obj, dst_obj)
        st = m_goal.add_subtask(transport_package, pkg_obj, dst_obj)
        pb.add_method(m_goal)

    # (B) booleans l0..lN
    N = len(prefix_actions)
    bools: List[Fluent] = []
    for i in range(N + 1):
        bf = pb.add_fluent(f"l{i}", BoolType(), default_initial_value=False)
        bools.append(bf)
    pb.set_initial_value(bools[0], True)

    # original domain actions require lN => fully observable environment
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

    # (C) rename prefix actions => unique_name + param typing + li pre/effects
    param_type_map: Dict[str, up.model.types.Type] = {
        "package": pb.user_type("Package"),
        "vehicle": pb.user_type("Vehicle"),
        "truck": pb.user_type("Truck"),
        "plane": pb.user_type("Airplane"),
        "src": pb.user_type("Loc"),
        "tgt": pb.user_type("Loc"),
        "l": pb.user_type("Loc")
    }

    cloned_actions: Dict[int, Tuple[str, InstantaneousAction]] = {}
    for i, (orig_name, param_dict) in enumerate(prefix_actions):
        unique_name = f"{orig_name}_prefix_{i}"
        typed_params = {}
        for k in param_dict.keys():
            typed_params[k] = param_type_map.get(k, pb.user_type("Loc"))

        prefix_act = InstantaneousAction(unique_name, **typed_params)
        in_bool = bools[i]
        out_bool = bools[i + 1]
        prefix_act.add_precondition(in_bool)
        prefix_act.add_effect(in_bool, False)
        prefix_act.add_effect(out_bool, True)
        pb.add_action(prefix_act)

        cloned_actions[i] = (orig_name, prefix_act)

    # param-based logic to match domain definitions
    city_ = pb.fluent("city")
    at_ = pb.fluent("at")
    loc_f = pb.fluent("loc")
    v_occ = pb.fluent("vehicle_occupied")

    for i, (orig_name, act_obj) in cloned_actions.items():
        if orig_name == "move":
            act_obj.add_precondition(Equals(at_(act_obj.parameter("truck")),
                                            act_obj.parameter("src")))
            act_obj.add_effect(at_(act_obj.parameter("truck")),
                               act_obj.parameter("tgt"))
        elif orig_name == "load":
            act_obj.add_precondition(Equals(at_(act_obj.parameter("vehicle")),
                                            act_obj.parameter("l")))
            act_obj.add_precondition(Equals(loc_f(act_obj.parameter("package")),
                                            act_obj.parameter("l")))
            act_obj.add_precondition(Not(v_occ(act_obj.parameter("vehicle"))))
            act_obj.add_effect(loc_f(act_obj.parameter("package")),
                               act_obj.parameter("vehicle"))
            act_obj.add_effect(v_occ(act_obj.parameter("vehicle")), True)
        elif orig_name == "unload":
            act_obj.add_precondition(Equals(at_(act_obj.parameter("vehicle")),
                                            act_obj.parameter("l")))
            act_obj.add_precondition(Equals(loc_f(act_obj.parameter("package")),
                                            act_obj.parameter("vehicle")))
            act_obj.add_precondition(v_occ(act_obj.parameter("vehicle")))
            act_obj.add_effect(loc_f(act_obj.parameter("package")),
                               act_obj.parameter("l"))
            act_obj.add_effect(v_occ(act_obj.parameter("vehicle")), False)
        elif orig_name == "fly-plane":
            act_obj.add_precondition(Equals(at_(act_obj.parameter("plane")),
                                            act_obj.parameter("src")))
            act_obj.add_effect(at_(act_obj.parameter("plane")),
                               act_obj.parameter("tgt"))

    # unify with c_move/c_load/c_unload/c_fly
    c_move = pb.get_task("c_move")
    c_load = pb.get_task("c_load")
    c_unload = pb.get_task("c_unload")
    c_fly = pb.get_task("c_fly")

    for i, (orig_name, act_obj) in cloned_actions.items():
        method_name = f"m_prefix_{orig_name}_{i}"
        if orig_name == "move":
            mm = Method(method_name, truck=pb.user_type("Truck"),
                        src=pb.user_type("Loc"),
                        tgt=pb.user_type("Loc"))
            mm.set_task(c_move,
                        mm.parameter("truck"),
                        mm.parameter("src"),
                        mm.parameter("tgt"))
            mm.add_subtask(act_obj,
                           mm.parameter("truck"),
                           mm.parameter("src"),
                           mm.parameter("tgt"))
            pb.add_method(mm)
        elif orig_name == "load":
            mm = Method(method_name,
                        package=pb.user_type("Package"),
                        vehicle=pb.user_type("Vehicle"),
                        l=pb.user_type("Loc"))
            mm.set_task(c_load,
                        mm.parameter("package"),
                        mm.parameter("vehicle"),
                        mm.parameter("l"))
            mm.add_subtask(act_obj,
                           mm.parameter("package"),
                           mm.parameter("vehicle"),
                           mm.parameter("l"))
            pb.add_method(mm)
        elif orig_name == "unload":
            mm = Method(method_name,
                        package=pb.user_type("Package"),
                        vehicle=pb.user_type("Vehicle"),
                        l=pb.user_type("Loc"))
            mm.set_task(c_unload,
                        mm.parameter("package"),
                        mm.parameter("vehicle"),
                        mm.parameter("l"))
            mm.add_subtask(act_obj,
                           mm.parameter("package"),
                           mm.parameter("vehicle"),
                           mm.parameter("l"))
            pb.add_method(mm)
        elif orig_name == "fly-plane":
            mm = Method(method_name,
                        plane=pb.user_type("Airplane"),
                        src=pb.user_type("Airport"),
                        tgt=pb.user_type("Airport"))
            mm.set_task(c_fly,
                        mm.parameter("plane"),
                        mm.parameter("src"),
                        mm.parameter("tgt"))
            mm.add_subtask(act_obj,
                           mm.parameter("plane"),
                           mm.parameter("src"),
                           mm.parameter("tgt"))
            pb.add_method(mm)

    # final => tI -> tG_task
    tn = pb.task_network
    s_goal = tn.add_subtask(tI, ident="selectGoal")
    s_end = tn.add_subtask(pb.get_task("tG_task"), ident="finalDummy")
    tn.set_ordered(s_goal, s_end)


###############################################################################
# III. Top-k enumeration approach
###############################################################################
def solve_pgr_topk(prefix_actions: List[Tuple[str, Dict[str, str]]],
                   candidate_goals: List[Tuple[str, str]],
                   k: int = 4) -> None:
    """
    Searches up to k recognized goals from the same domain by iteratively blocking
    the found top-level method.

    The algorithm flow:
      1) Build domain, apply two-step PGR transformation with 'prefix_actions' and 'candidate_goals'.
      2) recognized_goals = []
      3) For attempt in [1..k]:
         - Clone the domain
         - For each recognized method blocked so far, remove it from the method set => cannot be chosen again
         - Solve with an OneshotPlanner
         - If no plan found => break
         - If plan found, parse which top-level method (m_tI_GX) was used
           => recognized_goals.append(X)
           => block that method name
      4) If recognized_goals is empty => no plan found
      5) Otherwise compute frequency => probability
         => print distribution

    Args:
        prefix_actions: The observed prefix, e.g. [("move",{...}),("load",{...})].
        candidate_goals: The list of possible top-level goals, e.g. [("package1","loc2"), ...].
        k: up to k solutions enumerated. Default=4.
    """
    domain_pb: HierarchicalProblem = build_logistics_domain()
    add_pgr_transformation(domain_pb, prefix_actions, candidate_goals)

    recognized_goals: List[int] = []
    blocked_methods: set = set()

    for attempt in range(k):
        pb_copy: HierarchicalProblem = domain_pb.clone()

        # remove blocked goal methods from the copy
        for bm in blocked_methods:
            if bm in pb_copy.methods:
                pb_copy.methods.remove(pb_copy.method(bm))

        with OneshotPlanner(problem_kind=pb_copy.kind) as planner:
            result = planner.solve(pb_copy)
            if result.plan is None:
                print(f"[Iteration {attempt + 1}] No further plan found => status={result.status}")
                break

            plan_str: str = repr(result.plan)
            found_goal_idx: int | None = None
            # we look for 'm_tI_G<idx>()'
            for idx, (pkg, dst) in enumerate(candidate_goals, start=1):
                method_sig = f"m_tI_G{idx}()"
                if method_sig in plan_str:
                    found_goal_idx = idx
                    break

            if found_goal_idx is not None:
                print(f"[Iteration {attempt + 1}] Found a plan => recognized goal G{found_goal_idx}")
                recognized_goals.append(found_goal_idx)
                # block that method => won't pick the same top-level method again
                blocked_methods.add(f"m_tI_G{found_goal_idx}")
            else:
                print(f"[Iteration {attempt + 1}] Found a plan but no recognized goal method???")
                break

    if len(recognized_goals) == 0:
        print("No recognized goals in any plan. Possibly unsolvable or blocked all goals.")
        return

    freq: Counter = Counter(recognized_goals)
    total: int = sum(freq.values())
    print("\n=== Final recognized goals distribution (top-k) ===")
    for idx, (pkg, dst) in enumerate(candidate_goals, start=1):
        c = freq.get(idx, 0)
        if c > 0:
            p = c / total
            print(f"Goal G{idx}: transport-package({pkg}, {dst}), freq={c}, prob={p:.3f}")
    print("=== End of top-k enumeration ===")


###############################################################################
# DEMO
###############################################################################
if __name__ == "__main__":
    # We define 5 possible candidate goals here:
    #   G1 => package1->loc2
    #   G2 => package2->loc2
    #   G3 => package1->airport2
    #   G4 => package2->loc1
    #   G5 => package1->loc1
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
    print("=== Test #1: prefix=move->load, 5 candidate goals ===")
    solve_pgr_topk(prefix_1, candidate_goals, k=5)

    # Test #2
    prefix_2: List[Tuple[str, Dict[str, str]]] = [
        ("move", {"truck": "truck1", "src": "loc1", "tgt": "airport1"}),
        ("load", {"package": "package1", "vehicle": "truck1", "l": "airport1"}),
        ("move", {"truck": "truck1", "src": "airport1", "tgt": "loc1"}),
        ("unload", {"package": "package1", "vehicle": "truck1", "l": "loc1"}),
    ]
    print("\n=== Test #2: prefix=move->load->move->unload, 5 candidate goals ===")
    solve_pgr_topk(prefix_2, candidate_goals, k=5)

    # Test #3
    prefix_3: List[Tuple[str, Dict[str, str]]] = [
        ("fly-plane", {"plane": "airplane", "src": "airport2", "tgt": "airport1"}),
        ("load", {"package": "package2", "vehicle": "airplane", "l": "airport1"}),
        ("fly-plane", {"plane": "airplane", "src": "airport1", "tgt": "airport2"}),
    ]
    print("\n=== Test #3: prefix=fly-plane->load->fly-plane, 5 candidate goals ===")
    solve_pgr_topk(prefix_3, candidate_goals, k=5)
