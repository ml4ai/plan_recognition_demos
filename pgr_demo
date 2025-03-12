import unified_planning as up
from unified_planning.shortcuts import *
from unified_planning.model.htn import HierarchicalProblem, Method, Task

###############################################################################
# I. Build the Logistics Domain with occupant constraints,
#    and "compound tasks" for each primitive action.
###############################################################################
def build_logistics_domain() -> HierarchicalProblem:
    """
    Builds an HTN domain for a logistics scenario (two cities, occupant constraints),
    with c_move, c_load, c_unload, c_fly tasks for the main domain methods,
    so we can unify the prefix clones later.

    Returns:
        HierarchicalProblem: An HTN domain describing trucks, airplanes,
                             packages, occupant constraints, etc.
    """
    # Create an HTN hierarchical problem object
    pb: HierarchicalProblem = HierarchicalProblem()

    # 1) Define user types (Package, Loc, Airport, City, Vehicle, etc.)
    Package: UserType = UserType("Package")
    PackageLoc: UserType = UserType("PackageLoc")
    Loc: UserType = UserType("Loc", father=PackageLoc)
    Airport: UserType = UserType("Airport", father=Loc)
    City: UserType = UserType("City")

    Vehicle: UserType = UserType("Vehicle", father=PackageLoc)
    Truck: UserType = UserType("Truck", father=Vehicle)
    Airplane: UserType = UserType("Airplane", father=Vehicle)

    # 2) Define fluents
    # city(loc) => returns the city associated with the given location
    city: Fluent = pb.add_fluent("city", City, of=Loc)

    # loc(package) => returns the current location or container of a package
    loc: Fluent = pb.add_fluent("loc", PackageLoc, package=Package)

    # at(vehicle) => returns the location of a vehicle (truck or airplane)
    at: Fluent = pb.add_fluent("at", Loc, vehicle=Vehicle)

    # occupant constraint => vehicle_occupied(vehicle) => bool
    vehicle_occupied: Fluent = pb.add_fluent(
        "vehicle_occupied",
        BoolType(),
        vehicle=Vehicle,
        default_initial_value=False
    )

    # 3) Create objects + define initial states
    city1: Object = pb.add_object("city1", City)
    loc1: Object  = pb.add_object("loc1", Loc)
    pb.set_initial_value(city(loc1), city1)  # loc1 is in city1

    airport1: Object = pb.add_object("airport1", Airport)
    pb.set_initial_value(city(airport1), city1)  # airport1 is also in city1

    city2: Object = pb.add_object("city2", City)
    loc2: Object  = pb.add_object("loc2", Loc)
    pb.set_initial_value(city(loc2), city2)  # loc2 is in city2

    airport2: Object = pb.add_object("airport2", Airport)
    pb.set_initial_value(city(airport2), city2)

    truck1: Object = pb.add_object("truck1", Truck)
    pb.set_initial_value(at(truck1), loc1)

    truck2: Object = pb.add_object("truck2", Truck)
    pb.set_initial_value(at(truck2), loc2)

    airplane: Object = pb.add_object("airplane", Airplane)
    pb.set_initial_value(at(airplane), airport2)

    package1: Object = pb.add_object("package1", Package)
    pb.set_initial_value(loc(package1), airport1)

    package2: Object = pb.add_object("package2", Package)
    pb.set_initial_value(loc(package2), loc1)

    # 4) Define the original primitive actions (load, unload, move, fly-plane)

    # "load" => load(package, vehicle, location)
    load_act: InstantaneousAction = InstantaneousAction("load", package=Package, vehicle=Vehicle, l=Loc)
    load_act.add_precondition(Equals(at(load_act.vehicle), load_act.l))
    load_act.add_precondition(Equals(loc(load_act.package), load_act.l))
    load_act.add_precondition(Not(vehicle_occupied(load_act.vehicle)))
    load_act.add_effect(loc(load_act.package), load_act.vehicle)
    load_act.add_effect(vehicle_occupied(load_act.vehicle), True)
    pb.add_action(load_act)

    # "unload" => unload(package, vehicle, location)
    unload_act: InstantaneousAction = InstantaneousAction("unload", package=Package, vehicle=Vehicle, l=Loc)
    unload_act.add_precondition(Equals(at(unload_act.vehicle), unload_act.l))
    unload_act.add_precondition(Equals(loc(unload_act.package), unload_act.vehicle))
    unload_act.add_effect(loc(unload_act.package), unload_act.l)
    unload_act.add_effect(vehicle_occupied(unload_act.vehicle), False)
    pb.add_action(unload_act)

    # "move" => move(truck, src, tgt) same city => truck from src to tgt
    move_act: InstantaneousAction = InstantaneousAction("move", truck=Truck, src=Loc, tgt=Loc)
    move_act.add_precondition(Equals(city(move_act.src), city(move_act.tgt)))
    move_act.add_precondition(Equals(at(move_act.truck), move_act.src))
    move_act.add_effect(at(move_act.truck), move_act.tgt)
    pb.add_action(move_act)

    # "fly-plane" => airplane from one airport to another
    fly_act: InstantaneousAction = InstantaneousAction("fly-plane", plane=Airplane, src=Airport, tgt=Airport)
    fly_act.add_precondition(Equals(at(fly_act.plane), fly_act.src))
    fly_act.add_effect(at(fly_act.plane), fly_act.tgt)
    pb.add_action(fly_act)

    # 5) "compound tasks" c_load, c_unload, c_move, c_fly
    c_load: Task   = pb.add_task("c_load", package=Package, vehicle=Vehicle, l=Loc)
    c_unload: Task = pb.add_task("c_unload", package=Package, vehicle=Vehicle, l=Loc)
    c_move: Task   = pb.add_task("c_move",   truck=Truck, src=Loc, tgt=Loc)
    c_fly: Task    = pb.add_task("c_fly",    plane=Airplane, src=Airport, tgt=Airport)

    # c_load -> load action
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

    # c_unload -> unload action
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

    # c_move -> move action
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

    # Domain-level tasks referencing c_move, c_load, c_unload, c_fly
    # (like bring-truck, transport-package, etc.)
    bring_truck: Task = pb.add_task("bring-truck", truck=Truck, destination=Loc)

    # bring-truck-noop
    m_bt_noop: Method = Method("bring-truck-noop", truck=Truck, dest=Loc)
    m_bt_noop.set_task(bring_truck, m_bt_noop.parameter("truck"), m_bt_noop.parameter("dest"))
    m_bt_noop.add_precondition(Equals(at(m_bt_noop.parameter("truck")), m_bt_noop.parameter("dest")))
    pb.add_method(m_bt_noop)

    # bring-truck-move
    m_bt_move: Method = Method("bring-truck-move", truck=Truck, orig=Loc, dest=Loc)
    m_bt_move.set_task(bring_truck, m_bt_move.parameter("truck"), m_bt_move.parameter("dest"))
    m_bt_move.add_precondition(Equals(at(m_bt_move.parameter("truck")), m_bt_move.parameter("orig")))
    m_bt_move.add_precondition(Not(Equals(m_bt_move.parameter("orig"), m_bt_move.parameter("dest"))))
    m_bt_move.add_precondition(Equals(city(m_bt_move.parameter("orig")), city(m_bt_move.parameter("dest"))))
    st_bring_move = m_bt_move.add_subtask(c_move,
                                          m_bt_move.parameter("truck"),
                                          m_bt_move.parameter("orig"),
                                          m_bt_move.parameter("dest"))
    pb.add_method(m_bt_move)

    # bring-airplane
    bring_airplane: Task = pb.add_task("bring-airplane", plane=Airplane, destination=Airport)
    m_ba_noop: Method = Method("bring-airplane-noop", plane=Airplane, dest=Airport)
    m_ba_noop.set_task(bring_airplane, m_ba_noop.parameter("plane"), m_ba_noop.parameter("dest"))
    m_ba_noop.add_precondition(Equals(at(m_ba_noop.parameter("plane")), m_ba_noop.parameter("dest")))
    pb.add_method(m_ba_noop)

    m_ba_fly: Method = Method("bring-airplane-fly", plane=Airplane, orig=Airport, dest=Airport)
    m_ba_fly.set_task(bring_airplane, m_ba_fly.parameter("plane"), m_ba_fly.parameter("dest"))
    m_ba_fly.add_precondition(Equals(at(m_ba_fly.parameter("plane")), m_ba_fly.parameter("orig")))
    m_ba_fly.add_precondition(Not(Equals(m_ba_fly.parameter("orig"), m_ba_fly.parameter("dest"))))
    m_ba_fly.add_subtask(c_fly,
                         m_ba_fly.parameter("plane"),
                         m_ba_fly.parameter("orig"),
                         m_ba_fly.parameter("dest"))
    pb.add_method(m_ba_fly)

    transport_in_city: Task = pb.add_task("transport-in-city", package=Package, destination=Loc)
    m_tc_noop: Method = Method("transport-in-city-noop", package=Package, to=Loc)
    m_tc_noop.set_task(transport_in_city, m_tc_noop.parameter("package"), m_tc_noop.parameter("to"))
    m_tc_noop.add_precondition(Equals(loc(m_tc_noop.parameter("package")), m_tc_noop.parameter("to")))
    pb.add_method(m_tc_noop)

    m_tc_truck: Method = Method("transport-in-city-truck", package=Package, orig=Loc, to=Loc, truck=Truck)
    m_tc_truck.set_task(transport_in_city, m_tc_truck.parameter("package"), m_tc_truck.parameter("to"))
    m_tc_truck.add_precondition(Equals(loc(m_tc_truck.parameter("package")), m_tc_truck.parameter("orig")))
    m_tc_truck.add_precondition(Not(Equals(m_tc_truck.parameter("orig"), m_tc_truck.parameter("to"))))
    m_tc_truck.add_precondition(Equals(city(m_tc_truck.parameter("orig")), city(m_tc_truck.parameter("to"))))
    st1 = m_tc_truck.add_subtask(bring_truck, m_tc_truck.parameter("truck"), m_tc_truck.parameter("orig"))
    st2 = m_tc_truck.add_subtask(c_load, m_tc_truck.parameter("package"), m_tc_truck.parameter("truck"), m_tc_truck.parameter("orig"))
    st3 = m_tc_truck.add_subtask(bring_truck, m_tc_truck.parameter("truck"), m_tc_truck.parameter("to"))
    st4 = m_tc_truck.add_subtask(c_unload, m_tc_truck.parameter("package"), m_tc_truck.parameter("truck"), m_tc_truck.parameter("to"))
    m_tc_truck.set_ordered(st1, st2, st3, st4)
    pb.add_method(m_tc_truck)

    transport_between_cities: Task = pb.add_task("transport-between-cities", package=Package, destination=Loc)
    m_tbc_noop: Method = Method("transport-between-cities-noop", package=Package, dest=Loc)
    m_tbc_noop.set_task(transport_between_cities, m_tbc_noop.parameter("package"), m_tbc_noop.parameter("dest"))
    m_tbc_noop.add_precondition(Equals(loc(m_tbc_noop.parameter("package")), m_tbc_noop.parameter("dest")))
    pb.add_method(m_tbc_noop)

    m_tbc_full: Method = Method("transport-between-cities-full",
                                package=Package, origin=Loc, dest=Loc,
                                plane=Airplane, origin_airport=Airport, dest_airport=Airport)
    m_tbc_full.set_task(transport_between_cities,
                        m_tbc_full.parameter("package"),
                        m_tbc_full.parameter("dest"))
    m_tbc_full.add_precondition(Equals(loc(m_tbc_full.parameter("package")), m_tbc_full.parameter("origin")))
    m_tbc_full.add_precondition(Not(Equals(city(m_tbc_full.parameter("origin")), city(m_tbc_full.parameter("dest")))))
    m_tbc_full.add_precondition(Not(Equals(city(m_tbc_full.parameter("origin_airport")), city(m_tbc_full.parameter("dest_airport")))))
    stt1 = m_tbc_full.add_subtask(transport_in_city,
                                  m_tbc_full.parameter("package"),
                                  m_tbc_full.parameter("origin_airport"))
    stt2 = m_tbc_full.add_subtask(bring_airplane,
                                  m_tbc_full.parameter("plane"),
                                  m_tbc_full.parameter("origin_airport"))
    stt3 = m_tbc_full.add_subtask(c_load,
                                  m_tbc_full.parameter("package"),
                                  m_tbc_full.parameter("plane"),
                                  m_tbc_full.parameter("origin_airport"))
    stt4 = m_tbc_full.add_subtask(c_fly,
                                  m_tbc_full.parameter("plane"),
                                  m_tbc_full.parameter("origin_airport"),
                                  m_tbc_full.parameter("dest_airport"))
    stt5 = m_tbc_full.add_subtask(c_unload,
                                  m_tbc_full.parameter("package"),
                                  m_tbc_full.parameter("plane"),
                                  m_tbc_full.parameter("dest_airport"))
    stt6 = m_tbc_full.add_subtask(transport_in_city,
                                  m_tbc_full.parameter("package"),
                                  m_tbc_full.parameter("dest"))
    m_tbc_full.set_ordered(stt1, stt2, stt3, stt4, stt5, stt6)
    pb.add_method(m_tbc_full)

    transport_package: Task = pb.add_task("transport-package", package=Package, destination=PackageLoc)

    m_tpkg_sc: Method = Method("transport-package-same-city", package=Package, origin=Loc, dest=Loc)
    m_tpkg_sc.set_task(transport_package,
                       m_tpkg_sc.parameter("package"),
                       m_tpkg_sc.parameter("dest"))
    m_tpkg_sc.add_precondition(Equals(loc(m_tpkg_sc.parameter("package")), m_tpkg_sc.parameter("origin")))
    m_tpkg_sc.add_precondition(Equals(city(m_tpkg_sc.parameter("origin")), city(m_tpkg_sc.parameter("dest"))))
    sub_a = m_tpkg_sc.add_subtask(transport_in_city,
                                  m_tpkg_sc.parameter("package"),
                                  m_tpkg_sc.parameter("dest"))
    m_tpkg_sc.set_ordered(sub_a)
    pb.add_method(m_tpkg_sc)

    m_tpkg_dc: Method = Method("transport-package-different-cities", package=Package, origin=Loc, dest=Loc)
    m_tpkg_dc.set_task(transport_package,
                       m_tpkg_dc.parameter("package"),
                       m_tpkg_dc.parameter("dest"))
    m_tpkg_dc.add_precondition(Equals(loc(m_tpkg_dc.parameter("package")), m_tpkg_dc.parameter("origin")))
    m_tpkg_dc.add_precondition(Not(Equals(city(m_tpkg_dc.parameter("origin")), city(m_tpkg_dc.parameter("dest")))))
    sub_b = m_tpkg_dc.add_subtask(transport_between_cities,
                                  m_tpkg_dc.parameter("package"),
                                  m_tpkg_dc.parameter("dest"))
    m_tpkg_dc.set_ordered(sub_b)
    pb.add_method(m_tpkg_dc)

    return pb


###############################################################################
# II. The two-step PGR transformation
###############################################################################
def add_pgr_transformation(pb: HierarchicalProblem) -> None:
    """
    Swaps the prefix so that the first cloned action is load(package2, truck1, loc1),
    then the second cloned action is move(truck1, loc1, airport1).
    Each clone is defined with typed parameters so the final plan prints them
    (e.g. "load_clone(package2, truck1, loc1)", "move_clone(truck1, loc1, airport1)").

    We define tI => G1 or G2, and a final tG that depends on l2.
    """

    # A) new top-level task tI => G1 or G2
    tI: Task = pb.add_task("tI")
    transport_package_task: Task = pb.get_task("transport-package")

    # G1 => transport-package(package1, loc2)
    m_tI_G1: Method = Method("m_tI_G1")
    m_tI_G1.set_task(tI)
    pkg1 = pb.object("package1")
    loc2_ = pb.object("loc2")
    st_g1 = m_tI_G1.add_subtask(transport_package_task, pkg1, loc2_)
    m_tI_G1.set_ordered(st_g1)
    pb.add_method(m_tI_G1)

    # G2 => transport-package(package2, loc2)
    m_tI_G2: Method = Method("m_tI_G2")
    m_tI_G2.set_task(tI)
    pkg2 = pb.object("package2")
    st_g2 = m_tI_G2.add_subtask(transport_package_task, pkg2, loc2_)
    m_tI_G2.set_ordered(st_g2)
    pb.add_method(m_tI_G2)

    # B) booleans for prefix
    l0: Fluent = pb.add_fluent("l0", BoolType(), default_initial_value=True)
    l1: Fluent = pb.add_fluent("l1", BoolType(), default_initial_value=False)
    l2: Fluent = pb.add_fluent("l2", BoolType(), default_initial_value=False)

    # original actions require l2 => fully observable environment
    for act in pb.actions:
        if act.name not in ["move_clone", "load_clone", "tG"]:
            act.add_precondition(l2)

    #
    #  prefix #1 => load(package2, truck1, loc1)
    #  prefix #2 => move(truck1, loc1, airport1)
    #

    # define load_clone with typed parameters
    load_clone: InstantaneousAction = InstantaneousAction(
        "load_clone",
        package=pb.user_type("Package"),
        vehicle=pb.user_type("Vehicle"),
        l=pb.user_type("Loc")
    )
    truck1_ = pb.object("truck1")
    loc1_ = pb.object("loc1")
    pkg2_ = pb.object("package2")
    at_ = pb.fluent("at")
    loc_f = pb.fluent("loc")
    v_occ = pb.fluent("vehicle_occupied")

    # ensure this clone is recognized as param-based
    # preconditions
    load_clone.add_precondition(l0)
    load_clone.add_precondition(Equals(at_(load_clone.vehicle), load_clone.l))
    load_clone.add_precondition(Equals(loc_f(load_clone.package), load_clone.l))
    load_clone.add_precondition(Not(v_occ(load_clone.vehicle)))
    # effects
    load_clone.add_effect(loc_f(load_clone.package), load_clone.vehicle)
    load_clone.add_effect(v_occ(load_clone.vehicle), True)
    load_clone.add_effect(l0, False)
    load_clone.add_effect(l1, True)

    pb.add_action(load_clone)

    # define move_clone with typed parameters
    move_clone: InstantaneousAction = InstantaneousAction(
        "move_clone",
        truck=pb.user_type("Truck"),
        src=pb.user_type("Loc"),
        tgt=pb.user_type("Loc")
    )
    city_ = pb.fluent("city")

    # preconditions
    move_clone.add_precondition(l1)
    move_clone.add_precondition(Equals(city_(move_clone.src), city_(move_clone.tgt)))
    move_clone.add_precondition(Equals(at_(move_clone.truck), move_clone.src))

    # effects
    move_clone.add_effect(at_(move_clone.truck), move_clone.tgt)
    move_clone.add_effect(l1, False)
    move_clone.add_effect(l2, True)

    pb.add_action(move_clone)

    # define final tG => requires l2
    tG: InstantaneousAction = InstantaneousAction("tG")
    tG.add_precondition(l2)
    pb.add_action(tG)

    # c_move-> either move or move_clone
    c_move = pb.get_task("c_move")
    # define a method that unifies c_move(...) with move_clone(...)
    m_cmove_clone: Method = Method("m_c_move_clone",
                                   truck=pb.user_type("Truck"),
                                   src=pb.user_type("Loc"),
                                   tgt=pb.user_type("Loc"))
    m_cmove_clone.set_task(c_move,
                           m_cmove_clone.parameter("truck"),
                           m_cmove_clone.parameter("src"),
                           m_cmove_clone.parameter("tgt"))
    # pass them to the subtask so the plan prints "move_clone(truck1, loc1, airport1)"
    sub_mv = m_cmove_clone.add_subtask(
        move_clone,
        m_cmove_clone.parameter("truck"),
        m_cmove_clone.parameter("src"),
        m_cmove_clone.parameter("tgt")
    )
    pb.add_method(m_cmove_clone)

    # c_load-> either load or load_clone
    c_load = pb.get_task("c_load")
    m_cload_clone: Method = Method("m_c_load_clone",
                                   package=pb.user_type("Package"),
                                   vehicle=pb.user_type("Vehicle"),
                                   l=pb.user_type("Loc"))
    m_cload_clone.set_task(c_load,
                           m_cload_clone.parameter("package"),
                           m_cload_clone.parameter("vehicle"),
                           m_cload_clone.parameter("l"))
    # pass them to subtask => plan prints load_clone(package2, truck1, loc1)
    sub_ld = m_cload_clone.add_subtask(
        load_clone,
        m_cload_clone.parameter("package"),
        m_cload_clone.parameter("vehicle"),
        m_cload_clone.parameter("l")
    )
    pb.add_method(m_cload_clone)

    # define a tG_task => single subtask: tG
    tG_task: Task = pb.add_task("tG_task")
    mtg: Method = Method("meth_tg")
    mtg.set_task(tG_task)
    mtg.add_subtask(tG)
    pb.add_method(mtg)

    # in the initial task network => tI, then tG_task
    tn = pb.task_network
    s_goal = tn.add_subtask(tI, ident="selectGoal")
    s_end  = tn.add_subtask(tG_task, ident="finalDummy")
    tn.set_ordered(s_goal, s_end)

###############################################################################
# III. Solve the Problem and Print the Chosen Goal
###############################################################################
def solve_pgr() -> None:
    """
    Builds the domain, applies transformations with typed-parameter clones,
    solves the HTN problem, and prints which goal was recognized.
    """
    # 1) Build the domain
    pb: HierarchicalProblem = build_logistics_domain()

    # 2) Apply PGR transformations: swapped prefix + typed param for clones
    add_pgr_transformation(pb)

    # 3) Solve
    with OneshotPlanner(problem_kind=pb.kind) as planner:
        result = planner.solve(pb)
        if result.plan is None:
            print("No plan found. Status:", result.status)
        else:
            print("=== Found a plan with typed cloned actions ===")
            plan_str: str = repr(result.plan)
            print("Plan:", plan_str)

            # Check recognized goal:
            recognized_goal: str | None = None
            if "m_tI_G1()" in plan_str:
                recognized_goal = "G1: transport-package(package1, loc2)"
            elif "m_tI_G2()" in plan_str:
                recognized_goal = "G2: transport-package(package2, loc2)"

            if recognized_goal:
                print(f"=== Recognized Goal: {recognized_goal} ===")
            else:
                print("!!! Could not match any known goal in the plan !!!")


if __name__ == "__main__":
    solve_pgr()
