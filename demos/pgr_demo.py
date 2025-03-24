import unified_planning as up
from unified_planning.shortcuts import *
from unified_planning.model.htn import HierarchicalProblem, Method, Task
from typing import List, Dict, Tuple


###############################################################################
# I. Build the Logistics Domain
###############################################################################
def build_logistics_domain() -> HierarchicalProblem:
    """
    Builds an HTN domain for a logistics scenario (two cities, occupant constraints),
    with c_move, c_load, c_unload, c_fly tasks, plus expansions for transport-package,
    transport-in-city, and transport-between-cities.

    This ensures the solver can solve top-level "transport-package(...)" goals,
    and handle occupant constraints.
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
    city: Fluent = pb.add_fluent("city", City, of=Loc)
    loc: Fluent = pb.add_fluent("loc", PackageLoc, package=Package)
    at: Fluent = pb.add_fluent("at", PackageLoc, vehicle=Vehicle)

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

    # 4) Primitive actions: load, unload, move, fly-plane
    load_act: InstantaneousAction = InstantaneousAction("load", package=Package, vehicle=Vehicle, l=Loc)
    load_act.add_precondition(Equals(at(load_act.vehicle), load_act.l))
    load_act.add_precondition(Equals(loc(load_act.package), load_act.l))
    load_act.add_precondition(Not(vehicle_occupied(load_act.vehicle)))
    load_act.add_effect(loc(load_act.package), load_act.vehicle)
    load_act.add_effect(vehicle_occupied(load_act.vehicle), True)
    pb.add_action(load_act)

    unload_act: InstantaneousAction = InstantaneousAction("unload", package=Package, vehicle=Vehicle, l=Loc)
    # We ensure the vehicle is occupied prior to unload
    unload_act.add_precondition(vehicle_occupied(unload_act.vehicle))
    unload_act.add_precondition(Equals(at(unload_act.vehicle), unload_act.l))
    unload_act.add_precondition(Equals(loc(unload_act.package), unload_act.vehicle))
    unload_act.add_effect(loc(unload_act.package), unload_act.l)
    unload_act.add_effect(vehicle_occupied(unload_act.vehicle), False)
    pb.add_action(unload_act)

    move_act: InstantaneousAction = InstantaneousAction("move", truck=Truck, src=Loc, tgt=Loc)
    move_act.add_precondition(Equals(city(move_act.src), city(move_act.tgt)))
    move_act.add_precondition(Equals(at(move_act.truck), move_act.src))
    move_act.add_effect(at(move_act.truck), move_act.tgt)
    pb.add_action(move_act)

    fly_act: InstantaneousAction = InstantaneousAction("fly-plane", plane=Airplane, src=Airport, tgt=Airport)
    fly_act.add_precondition(Equals(at(fly_act.plane), fly_act.src))
    fly_act.add_effect(at(fly_act.plane), fly_act.tgt)
    pb.add_action(fly_act)

    # 5) "compound" tasks: c_load, c_unload, c_move, c_fly
    c_load = pb.add_task("c_load", package=Package, vehicle=Vehicle, l=Loc)
    c_unload = pb.add_task("c_unload", package=Package, vehicle=Vehicle, l=Loc)
    c_move = pb.add_task("c_move", truck=Truck, src=Loc, tgt=Loc)
    c_fly = pb.add_task("c_fly", plane=Airplane, src=Airport, tgt=Airport)

    # c_load -> load
    m_c_load_orig: Method = Method("m_c_load_original", package=Package, vehicle=Vehicle, l=Loc)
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
    m_c_unload_orig: Method = Method("m_c_unload_original", package=Package, vehicle=Vehicle, l=Loc)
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
    m_c_move_orig: Method = Method("m_c_move_original", truck=Truck, src=Loc, tgt=Loc)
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
    m_c_fly_orig: Method = Method("m_c_fly_original", plane=Airplane, src=Airport, tgt=Airport)
    m_c_fly_orig.set_task(c_fly,
                          m_c_fly_orig.parameter("plane"),
                          m_c_fly_orig.parameter("src"),
                          m_c_fly_orig.parameter("tgt"))
    m_c_fly_orig.add_subtask(fly_act,
                             m_c_fly_orig.parameter("plane"),
                             m_c_fly_orig.parameter("src"),
                             m_c_fly_orig.parameter("tgt"))
    pb.add_method(m_c_fly_orig)

    # 6) Domain-level expansions so "transport-package" can be solved:
    transport_package = pb.add_task("transport-package", package=Package, destination=PackageLoc)

    # same-city method
    m_tpkg_sc = Method("transport-package-same-city", package=Package, origin=Loc, dest=Loc)
    m_tpkg_sc.set_task(transport_package,
                       m_tpkg_sc.parameter("package"),
                       m_tpkg_sc.parameter("dest"))
    m_tpkg_sc.add_precondition(Equals(loc(m_tpkg_sc.parameter("package")),
                                      m_tpkg_sc.parameter("origin")))
    m_tpkg_sc.add_precondition(Equals(city(m_tpkg_sc.parameter("origin")),
                                      city(m_tpkg_sc.parameter("dest"))))
    transport_in_city = pb.add_task("transport-in-city", package=Package, destination=Loc)

    # expansions for "transport-in-city": no-op if already at destination
    m_tc_noop = Method("transport-in-city-noop", package=Package, to=Loc)
    m_tc_noop.set_task(transport_in_city, m_tc_noop.parameter("package"), m_tc_noop.parameter("to"))
    m_tc_noop.add_precondition(Equals(loc(m_tc_noop.parameter("package")),
                                      m_tc_noop.parameter("to")))
    pb.add_method(m_tc_noop)

    # expansions for "transport-in-city": truck-based
    m_tc_truck = Method("transport-in-city-truck", package=Package, orig=Loc, to=Loc, truck=Truck)
    m_tc_truck.set_task(transport_in_city, m_tc_truck.parameter("package"), m_tc_truck.parameter("to"))
    m_tc_truck.add_precondition(Equals(loc(m_tc_truck.parameter("package")),
                                       m_tc_truck.parameter("orig")))
    m_tc_truck.add_precondition(Not(Equals(m_tc_truck.parameter("orig"),
                                           m_tc_truck.parameter("to"))))
    m_tc_truck.add_precondition(Equals(city(m_tc_truck.parameter("orig")),
                                       city(m_tc_truck.parameter("to"))))
    bring_truck = pb.add_task("bring-truck", truck=Truck, destination=Loc)

    # expansions of "bring-truck"
    m_bt_noop = Method("bring-truck-noop", truck=Truck, dest=Loc)
    m_bt_noop.set_task(bring_truck, m_bt_noop.parameter("truck"), m_bt_noop.parameter("dest"))
    m_bt_noop.add_precondition(Equals(at(m_bt_noop.parameter("truck")),
                                      m_bt_noop.parameter("dest")))
    pb.add_method(m_bt_noop)

    m_bt_move = Method("bring-truck-move", truck=Truck, orig=Loc, dest=Loc)
    m_bt_move.set_task(bring_truck, m_bt_move.parameter("truck"), m_bt_move.parameter("dest"))
    m_bt_move.add_precondition(Equals(at(m_bt_move.parameter("truck")),
                                      m_bt_move.parameter("orig")))
    m_bt_move.add_precondition(Not(Equals(m_bt_move.parameter("orig"),
                                          m_bt_move.parameter("dest"))))
    m_bt_move.add_precondition(Equals(city(m_bt_move.parameter("orig")),
                                      city(m_bt_move.parameter("dest"))))
    st_bring_move = m_bt_move.add_subtask(pb.get_task("c_move"),
                                          m_bt_move.parameter("truck"),
                                          m_bt_move.parameter("orig"),
                                          m_bt_move.parameter("dest"))
    pb.add_method(m_bt_move)

    # load + unload approach within "transport-in-city"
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

    # different-cities => "transport-between-cities"
    m_tpkg_dc = Method("transport-package-different-cities", package=Package, origin=Loc, dest=Loc)
    m_tpkg_dc.set_task(transport_package,
                       m_tpkg_dc.parameter("package"),
                       m_tpkg_dc.parameter("dest"))
    m_tpkg_dc.add_precondition(Equals(loc(m_tpkg_dc.parameter("package")),
                                      m_tpkg_dc.parameter("origin")))
    m_tpkg_dc.add_precondition(Not(Equals(city(m_tpkg_dc.parameter("origin")),
                                          city(m_tpkg_dc.parameter("dest")))))

    transport_between_cities = pb.add_task("transport-between-cities",
                                           package=Package, destination=Loc)

    # expansions of "transport-between-cities"
    m_tbc_noop = Method("transport-between-cities-noop", package=Package, dest=Loc)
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
    m_tbc_full.add_precondition(Not(Equals(city(m_tbc_full.parameter("origin_airport")),
                                           city(m_tbc_full.parameter("dest_airport")))))

    transport_in_city_2 = pb.get_task("transport-in-city")
    stt1 = m_tbc_full.add_subtask(transport_in_city_2,
                                  m_tbc_full.parameter("package"),
                                  m_tbc_full.parameter("origin_airport"))
    bring_airplane = pb.add_task("bring-airplane", plane=Airplane, destination=Airport)

    # expansions bring-airplane
    m_ba_noop = Method("bring-airplane-noop", plane=Airplane, dest=Airport)
    m_ba_noop.set_task(bring_airplane,
                       m_ba_noop.parameter("plane"),
                       m_ba_noop.parameter("dest"))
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

    # subtask => transport-between-cities
    sub_dc = m_tpkg_dc.add_subtask(transport_between_cities,
                                   m_tpkg_dc.parameter("package"),
                                   m_tpkg_dc.parameter("dest"))
    m_tpkg_dc.set_ordered(sub_dc)
    pb.add_method(m_tpkg_dc)

    return pb


###############################################################################
# II. The two-step PGR transformation: we rename actions internally
###############################################################################
def add_pgr_transformation(
        pb: HierarchicalProblem,
        prefix_actions: List[Tuple[str, Dict[str, str]]],
        candidate_goals: List[Tuple[str, str]]
) -> None:
    """
    Extends the domain with:
      1) A new top-level task 'tI' => multiple candidate goals.
      2) A list of prefix actions (e.g. "load", "move", "unload", "fly-plane")
         from the user. We will rename them internally to "load_prefix_0", etc.
      3) We enforce them in order with booleans l0..lN, and unify them
         with the compound tasks c_load, c_unload, c_move, c_fly accordingly.
      4) A final tG ensures the plan ends after prefix is enforced.

    Args:
        pb: The HierarchicalProblem domain.
        prefix_actions: A list of (action_name, param_dict) using original names
                        e.g. [("move", {"truck":"truck1","src":"loc1","tgt":"airport1"}),
                              ("load", {...}), ...]
        candidate_goals: A list of (package, location) for possible transport-package goals.
    """
    # A) tI => candidate goals
    tI: Task = pb.add_task("tI")
    transport_package_task: Task = pb.get_task("transport-package")
    for idx, (pkg_name, dest_name) in enumerate(candidate_goals, start=1):
        method_name = f"m_tI_G{idx}"
        m_goal = Method(method_name)
        m_goal.set_task(tI)
        pkg_obj = pb.object(pkg_name)
        dest_obj = pb.object(dest_name)
        st = m_goal.add_subtask(transport_package_task, pkg_obj, dest_obj)
        pb.add_method(m_goal)

    # B) booleans l0..lN
    num_prefix = len(prefix_actions)
    bool_list = []
    for i in range(num_prefix + 1):
        bf = pb.add_fluent(f"l{i}", BoolType(), default_initial_value=False)
        bool_list.append(bf)
    pb.set_initial_value(bool_list[0], True)

    # all domain actions (except final tG) require lN if not an internally renamed prefix
    for act in pb.actions:
        if act.name != "tG":
            # if we have not appended "_prefix_", it's a domain action
            if "_prefix_" not in act.name:
                act.add_precondition(bool_list[num_prefix])

    # final dummy action tG => requires lN
    tG_act = InstantaneousAction("tG")
    tG_act.add_precondition(bool_list[num_prefix])
    pb.add_action(tG_act)

    tG_task = pb.add_task("tG_task")
    m_tg = Method("m_tg")
    m_tg.set_task(tG_task)
    m_tg.add_subtask(tG_act)
    pb.add_method(m_tg)

    # C) rename prefix actions e.g. "load" -> "load_prefix_0"
    param_type_map = {
        "package": pb.user_type("Package"),
        "vehicle": pb.user_type("Vehicle"),
        "truck": pb.user_type("Truck"),
        "plane": pb.user_type("Airplane"),
        "src": pb.user_type("Loc"),
        "tgt": pb.user_type("Loc"),
        "l": pb.user_type("Loc")
    }

    cloned_actions = {}
    for i, (original_name, param_dict) in enumerate(prefix_actions):
        # e.g. "load" -> "load_prefix_0"
        unique_name = f"{original_name}_prefix_{i}"
        typed_params = {}
        for k in param_dict.keys():
            typed_params[k] = param_type_map.get(k, pb.user_type("Loc"))

        clone_act = InstantaneousAction(unique_name, **typed_params)
        in_bool = bool_list[i]
        out_bool = bool_list[i + 1]
        clone_act.add_precondition(in_bool)
        clone_act.add_effect(in_bool, False)
        clone_act.add_effect(out_bool, True)
        pb.add_action(clone_act)
        cloned_actions[i] = (original_name, clone_act)

    # param-based logic to mirror domain actions
    city_ = pb.fluent("city")
    at_ = pb.fluent("at")
    loc_f = pb.fluent("loc")
    v_occ = pb.fluent("vehicle_occupied")

    for i, (original_name, clone_act) in cloned_actions.items():
        if original_name == "move":
            # mimic move logic
            clone_act.add_precondition(Equals(city_(clone_act.parameter("src")),
                                              city_(clone_act.parameter("tgt"))))
            clone_act.add_precondition(Equals(at_(clone_act.parameter("truck")),
                                              clone_act.parameter("src")))
            clone_act.add_effect(at_(clone_act.parameter("truck")),
                                 clone_act.parameter("tgt"))

        elif original_name == "load":
            # mimic load logic
            clone_act.add_precondition(Equals(at_(clone_act.parameter("vehicle")),
                                              clone_act.parameter("l")))
            clone_act.add_precondition(Equals(loc_f(clone_act.parameter("package")),
                                              clone_act.parameter("l")))
            clone_act.add_precondition(Not(v_occ(clone_act.parameter("vehicle"))))
            clone_act.add_effect(loc_f(clone_act.parameter("package")),
                                 clone_act.parameter("vehicle"))
            clone_act.add_effect(v_occ(clone_act.parameter("vehicle")), True)

        elif original_name == "unload":
            # mimic unload logic
            clone_act.add_precondition(Equals(at_(clone_act.parameter("vehicle")),
                                              clone_act.parameter("l")))
            clone_act.add_precondition(Equals(loc_f(clone_act.parameter("package")),
                                              clone_act.parameter("vehicle")))
            clone_act.add_precondition(v_occ(clone_act.parameter("vehicle")))
            clone_act.add_effect(loc_f(clone_act.parameter("package")),
                                 clone_act.parameter("l"))
            clone_act.add_effect(v_occ(clone_act.parameter("vehicle")), False)

        elif original_name == "fly-plane":
            # mimic fly-plane logic
            clone_act.add_precondition(Equals(at_(clone_act.parameter("plane")),
                                              clone_act.parameter("src")))
            clone_act.add_effect(at_(clone_act.parameter("plane")),
                                 clone_act.parameter("tgt"))

    # D) unify with c_ tasks
    c_move = pb.get_task("c_move")
    c_load = pb.get_task("c_load")
    c_unload = pb.get_task("c_unload")
    c_fly = pb.get_task("c_fly")

    for i, (orig_name, clone_act) in cloned_actions.items():
        # produce unique method name
        method_name = f"m_prefix_{orig_name}_{i}"
        if orig_name == "move":
            m_cmove_clone = Method(method_name,
                                   truck=pb.user_type("Truck"),
                                   src=pb.user_type("Loc"),
                                   tgt=pb.user_type("Loc"))
            m_cmove_clone.set_task(c_move,
                                   m_cmove_clone.parameter("truck"),
                                   m_cmove_clone.parameter("src"),
                                   m_cmove_clone.parameter("tgt"))
            m_cmove_clone.add_subtask(clone_act,
                                      m_cmove_clone.parameter("truck"),
                                      m_cmove_clone.parameter("src"),
                                      m_cmove_clone.parameter("tgt"))
            pb.add_method(m_cmove_clone)

        elif orig_name == "load":
            m_cload_clone = Method(method_name,
                                   package=pb.user_type("Package"),
                                   vehicle=pb.user_type("Vehicle"),
                                   l=pb.user_type("Loc"))
            m_cload_clone.set_task(c_load,
                                   m_cload_clone.parameter("package"),
                                   m_cload_clone.parameter("vehicle"),
                                   m_cload_clone.parameter("l"))
            m_cload_clone.add_subtask(clone_act,
                                      m_cload_clone.parameter("package"),
                                      m_cload_clone.parameter("vehicle"),
                                      m_cload_clone.parameter("l"))
            pb.add_method(m_cload_clone)

        elif orig_name == "unload":
            m_cunload_clone = Method(method_name,
                                     package=pb.user_type("Package"),
                                     vehicle=pb.user_type("Vehicle"),
                                     l=pb.user_type("Loc"))
            m_cunload_clone.set_task(c_unload,
                                     m_cunload_clone.parameter("package"),
                                     m_cunload_clone.parameter("vehicle"),
                                     m_cunload_clone.parameter("l"))
            m_cunload_clone.add_subtask(clone_act,
                                        m_cunload_clone.parameter("package"),
                                        m_cunload_clone.parameter("vehicle"),
                                        m_cunload_clone.parameter("l"))
            pb.add_method(m_cunload_clone)

        elif orig_name == "fly-plane":
            m_cfly_clone = Method(method_name,
                                  plane=pb.user_type("Airplane"),
                                  src=pb.user_type("Airport"),
                                  tgt=pb.user_type("Airport"))
            m_cfly_clone.set_task(c_fly,
                                  m_cfly_clone.parameter("plane"),
                                  m_cfly_clone.parameter("src"),
                                  m_cfly_clone.parameter("tgt"))
            m_cfly_clone.add_subtask(clone_act,
                                     m_cfly_clone.parameter("plane"),
                                     m_cfly_clone.parameter("src"),
                                     m_cfly_clone.parameter("tgt"))
            pb.add_method(m_cfly_clone)

    # final initial task network => tI -> tG_task
    tn = pb.task_network
    s_goal = tn.add_subtask(tI, ident="selectGoal")
    s_end = tn.add_subtask(pb.get_task("tG_task"), ident="finalDummy")
    tn.set_ordered(s_goal, s_end)


###############################################################################
# III. Solve the Problem with the updated prefix
###############################################################################
def solve_pgr(prefix_actions: List[Tuple[str, Dict[str, str]]],
              candidate_goals: List[Tuple[str, str]]) -> None:
    """
    Builds the domain, calls add_pgr_transformation with the given prefix_actions
    (using original action names like "move", "load", "unload", "fly-plane")
    and candidate_goals, solves, then prints recognized plan + which goal.

    Args:
        prefix_actions: For example:
            [("move", {"truck":"truck1","src":"loc1","tgt":"airport1"}),
             ("load", {"package":"package2","vehicle":"truck1","l":"airport1"}),
             ("unload", {"package":"package2","vehicle":"truck1","l":"loc1"})]
        candidate_goals: e.g. [("package1","loc2"), ("package2","loc1")]
    """
    pb: HierarchicalProblem = build_logistics_domain()
    add_pgr_transformation(pb, prefix_actions, candidate_goals)

    with OneshotPlanner(problem_kind=pb.kind) as planner:
        result = planner.solve(pb)
        if result.plan is None:
            print("No plan found. Status:", result.status)
        else:
            print("\n=== Found a plan with the chosen prefix and candidate goals ===")
            plan_str: str = repr(result.plan)
            print("Plan:\n", plan_str)

            recognized_goal: str | None = None
            for idx, (pkg_name, dest_name) in enumerate(candidate_goals, start=1):
                method_name = f"m_tI_G{idx}()"
                if method_name in plan_str:
                    recognized_goal = f"G{idx}: transport-package({pkg_name}, {dest_name})"
                    break

            if recognized_goal:
                print(f"=== Recognized Goal: {recognized_goal} ===")
            else:
                print("!!! Could not match any known goal in the plan !!!")


###############################################################################
# TESTS
###############################################################################
if __name__ == "__main__":
    # TEST A: prefix=[("load", ...), ("move", ...)], goals => G1 or G2
    test_prefix_A = [
        ("load", {"package": "package2", "vehicle": "truck1", "l": "loc1"}),
        ("move", {"truck": "truck1", "src": "loc1", "tgt": "airport1"})
    ]
    test_goals_A = [("package1", "loc2"), ("package2", "loc2")]
    print("=== TEST A: prefix=load->move, G1=package1->loc2, G2=package2->loc2 ===")
    solve_pgr(test_prefix_A, test_goals_A)

    # TEST B: prefix=[move->load->move->unload], then goals => G1 or G2
    test_prefix_B = [
        ("move", {"truck": "truck1", "src": "loc1", "tgt": "airport1"}),
        ("load", {"package": "package1", "vehicle": "truck1", "l": "airport1"}),
        ("move", {"truck": "truck1", "src": "airport1", "tgt": "loc1"}),
        ("unload", {"package": "package1", "vehicle": "truck1", "l": "loc1"})
    ]
    test_goals_B = [("package1", "loc1"), ("package2", "airport2")]
    print("\n=== TEST B: prefix=move->load->move->unload, G1=package1->loc1, G2=package2->airport2 ===")
    solve_pgr(test_prefix_B, test_goals_B)

    # TEST C: prefix=[fly-plane->load->fly-plane->unload], goals => G1 or G2
    test_prefix_C = [
        ("fly-plane", {"plane": "airplane", "src": "airport2", "tgt": "airport1"}),
        ("load", {"package": "package1", "vehicle": "airplane", "l": "airport1"}),
        ("fly-plane", {"plane": "airplane", "src": "airport1", "tgt": "airport2"}),
        ("unload", {"package": "package1", "vehicle": "airplane", "l": "airport2"})
    ]
    test_goals_C = [("package1", "loc2"), ("package1", "loc1")]
    print("\n=== TEST C: prefix=fly-plane->load->fly-plane->unload, G1=package1->loc2, G2=package1->loc1 ===")
    solve_pgr(test_prefix_C, test_goals_C)
