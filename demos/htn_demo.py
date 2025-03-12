import unified_planning as up
from unified_planning.shortcuts import *
from unified_planning.model.htn import HierarchicalProblem, Method, Task

###############################################################################
# I. Build the Logistics HTN Domain with Extra Constraints
###############################################################################
"""
This code creates a HierarchicalProblem instance (pb) representing a logistics domain
where each vehicle can only carry one package at a time. It defines:
  - Types for Packages, Locations, Airports, Cities, Vehicles (Trucks, Airplanes).
  - Fluents for city(loc), loc(package), at(vehicle), and vehicle_occupied(vehicle).
  - Objects representing two cities, each with one location and an airport,
    plus two trucks, one airplane, and two packages.
  - Primitive actions (load, unload, move, fly-plane),
    enforcing occupant constraints and city-located logic.
  - High-level tasks (bring-truck, bring-airplane, transport-in-city,
    transport-between-cities, transport-package)
    along with HTN methods decomposing each task into subtasks.
"""

# Create a hierarchical planning problem instead of a flat Problem
pb: HierarchicalProblem = HierarchicalProblem()

# Define specialized user types
Package: UserType = UserType("Package")
PackageLoc: UserType = UserType("PackageLoc")
Loc: UserType = UserType("Location", father=PackageLoc)
Airport: UserType = UserType("Airport", father=Loc)
City: UserType = UserType("City")

Vehicle: UserType = UserType("Vehicle", father=PackageLoc)
Truck: UserType = UserType("Truck", father=Vehicle)
Airplane: UserType = UserType("Airplane", father=Vehicle)

# Define a fluent 'city(loc)' to get which city a given location belongs to
city: Fluent = pb.add_fluent("city", City, of=Loc)

# Define a fluent 'loc(package)' to get the current position of a package
loc: Fluent = pb.add_fluent("loc", PackageLoc, package=Package)

# Define a fluent 'at(vehicle)' to get the current position of a vehicle
at: Fluent = pb.add_fluent("at", Loc, vehicle=Vehicle)

# Define a Boolean fluent 'vehicle_occupied(vehicle)' indicating
# whether the vehicle is already carrying a package
vehicle_occupied: Fluent = pb.add_fluent(
    "vehicle_occupied", BoolType(), vehicle=Vehicle, default_initial_value=False
)

# Create city1 with loc1 and airport1
city1 = pb.add_object("city1", City)
loc1 = pb.add_object("loc1", Loc)
pb.set_initial_value(city(loc1), city1)
airport1 = pb.add_object("airport1", Airport)
pb.set_initial_value(city(airport1), city1)

# Create city2 with loc2 and airport2
city2 = pb.add_object("city2", City)
loc2 = pb.add_object("loc2", Loc)
pb.set_initial_value(city(loc2), city2)
airport2 = pb.add_object("airport2", Airport)
pb.set_initial_value(city(airport2), city2)

# Create two trucks and one airplane
truck1 = pb.add_object("truck1", Truck)
pb.set_initial_value(at(truck1), loc1)

truck2 = pb.add_object("truck2", Truck)
pb.set_initial_value(at(truck2), loc2)

airplane = pb.add_object("airplane", Airplane)
pb.set_initial_value(at(airplane), airport2)

# Create two packages
package1 = pb.add_object("package1", Package)
pb.set_initial_value(loc(package1), airport1)

package2 = pb.add_object("package2", Package)
pb.set_initial_value(loc(package2), loc1)

###############################################################################
# II. Define Primitive Actions
###############################################################################

# 1) load: load(package, vehicle, l)
#    - Pre: the vehicle and package are both at location l,
#           and the vehicle is not already occupied
#    - Effect: move the package into the vehicle, mark vehicle as occupied
load: InstantaneousAction = InstantaneousAction("load", package=Package, vehicle=Vehicle, l=Loc)
load.add_precondition(Equals(at(load.vehicle), load.l))
load.add_precondition(Equals(loc(load.package), load.l))
load.add_precondition(Not(vehicle_occupied(load.vehicle)))  # Only load if not occupied
load.add_effect(loc(load.package), load.vehicle)  # The package is in the vehicle
load.add_effect(vehicle_occupied(load.vehicle), True)  # Mark the vehicle as occupied
pb.add_action(load)

# 2) unload: unload(package, vehicle, l)
#    - Pre: the vehicle is at l, the package is in the vehicle, and occupant must be True
#    - Effect: move the package back to location l, mark vehicle as free
unload: InstantaneousAction = InstantaneousAction("unload", package=Package, vehicle=Vehicle, l=Loc)
unload.add_precondition(Equals(at(unload.vehicle), unload.l))
unload.add_precondition(Equals(loc(unload.package), unload.vehicle))
unload.add_precondition(vehicle_occupied(unload.vehicle))  # Must be occupied to unload
unload.add_effect(loc(unload.package), unload.l)
unload.add_effect(vehicle_occupied(unload.vehicle), False)
pb.add_action(unload)

# 3) move: move(truck, src, tgt)
#    - Pre: the truck is at src, and src and tgt belong to the same city
#    - Effect: the truck is now at tgt
move: InstantaneousAction = InstantaneousAction("move", truck=Truck, src=Loc, tgt=Loc)
move.add_precondition(Equals(city(move.src), city(move.tgt)))
move.add_precondition(Equals(at(move.truck), move.src))
move.add_effect(at(move.truck), move.tgt)
pb.add_action(move)

# 4) fly-plane: fly-plane(plane, src, tgt)
#    - Pre: plane is at src
#    - Effect: plane is at tgt
fly_plane: InstantaneousAction = InstantaneousAction("fly-plane", plane=Airplane, src=Airport, tgt=Airport)
fly_plane.add_precondition(Equals(at(fly_plane.plane), fly_plane.src))
fly_plane.add_effect(at(fly_plane.plane), fly_plane.tgt)
pb.add_action(fly_plane)


###############################################################################
# III. Helper Solve Function
###############################################################################
def solve(pb: Problem, verbose: bool = True) -> None:
    """
    solve(pb, verbose=True) -> None

    A helper function that invokes a oneshot planner to solve
    the given hierarchical problem and prints the resulting plan.
    If no plan is found, it prints the error status.
    """
    result = OneshotPlanner(problem_kind=pb.kind).solve(pb)
    if result.plan is not None:
        print("Plan:", repr(result.plan) if verbose else str(result.plan))
    else:
        print("Error:", result.status)


###############################################################################
# IV. Define High-Level Tasks and Methods
###############################################################################

# 1) bring-truck(truck, destination)
#    - A high-level task that ensures a given truck ends up at a specified location
bring_truck: Task = pb.add_task("bring-truck", truck=Truck, destination=Loc)

# Option 1: truck is already at destination -> no subtasks needed
m: Method = Method("bring-truck-noop", truck=Truck, dest=Loc)
m.set_task(bring_truck, m.truck, m.dest)
m.add_precondition(Equals(at(m.truck), m.dest))
pb.add_method(m)

# Option 2: truck is not at destination -> must move it
m = Method("bring-truck-move", truck=Truck, orig=Loc, dest=Loc)
m.set_task(bring_truck, m.truck, m.dest)
m.add_precondition(Equals(at(m.truck), m.orig))  # The truck is at 'orig'
m.add_precondition(Not(Equals(m.orig, m.dest)))  # 'orig' != 'dest'
m.add_precondition(Equals(city(m.orig), city(m.dest)))  # both in the same city
# Subtask: move(truck, orig, dest)
m.add_subtask(move, m.truck, m.orig, m.dest, ident="move-subtask")
pb.add_method(m)

# 2) bring-airplane(plane, destination)
#    - A high-level task ensuring an airplane ends at a specific airport
bring_airplane: Task = pb.add_task("bring-airplane", plane=Airplane, destination=Airport)

# Option 1: airplane already at destination -> no subtasks
m = Method("bring-airplane-noop", plane=Airplane, dest=Airport)
m.set_task(bring_airplane, m.plane, m.dest)
m.add_precondition(Equals(at(m.plane), m.dest))
pb.add_method(m)

# Option 2: airplane not at destination, must fly
m = Method("bring-airplane-fly", plane=Airplane, orig=Airport, dest=Airport)
m.set_task(bring_airplane, m.plane, m.dest)
m.add_precondition(Equals(at(m.plane), m.orig))
m.add_precondition(Not(Equals(m.orig, m.dest)))
# subtask: fly-plane(plane, orig, dest)
t1 = m.add_subtask(fly_plane, m.plane, m.orig, m.dest)
m.set_ordered(t1)
pb.add_method(m)

# 3) transport-in-city(package, destination)
#    - Transport a given package to destination if it is in the same city
transport_in_city: Task = pb.add_task("transport-in-city", package=Package, destination=Loc)

# Option 1: package already at the destination -> no subtasks
m = Method("transport-in-city-noop", package=Package, to=Loc)
m.set_task(transport_in_city, m.package, m.to)
# If the package is already at the target location
m.add_precondition(Equals(loc(m.package), m.to))
pb.add_method(m)

# Option 2: package not at destination -> use a truck in the same city
m = Method("transport-in-city-truck", package=Package, orig=Loc, to=Loc, truck=Truck)
m.set_task(transport_in_city, m.package, m.to)
m.add_precondition(Equals(loc(m.package), m.orig))  # package at 'orig'
m.add_precondition(Not(Equals(m.orig, m.to)))  # 'orig' != 'to'
m.add_precondition(Equals(city(m.orig), city(m.to)))  # same city
# Subtasks: bring truck to 'orig', load package, bring truck to 'to', unload
t1 = m.add_subtask(bring_truck, m.truck, m.orig)
t2 = m.add_subtask(load, m.package, m.truck, m.orig)
t3 = m.add_subtask(bring_truck, m.truck, m.to)
t4 = m.add_subtask(unload, m.package, m.truck, m.to)
m.set_ordered(t1, t2, t3, t4)
pb.add_method(m)

# 4) transport-between-cities(package, destination)
#    - Transport a package between different cities
transport_between_cities: Task = pb.add_task("transport-between-cities", package=Package, destination=Loc)

# Method: if the package is already at the final location -> no subtasks
m = Method("transport-between-cities-noop", package=Package, dest=Loc)
m.set_task(transport_between_cities, m.package, m.dest)
m.add_precondition(Equals(loc(m.package), m.dest))
pb.add_method(m)

# Method: full city-to-city transport via an airplane
m = Method("transport-between-cities-full", package=Package, origin=Loc, dest=Loc,
           plane=Airplane, origin_airport=Airport, dest_airport=Airport)
m.set_task(transport_between_cities, m.parameter("package"), m.parameter("dest"))
# The package must start at 'origin' in a different city from 'dest'
# with different airports as well
m.add_precondition(Equals(loc(m.parameter("package")), m.parameter("origin")))
m.add_precondition(Not(Equals(city(m.parameter("origin")), city(m.parameter("dest")))))
m.add_precondition(Not(Equals(city(m.parameter("origin_airport")), city(m.parameter("dest_airport")))))
# Subtasks: in-city to origin_airport, bring_airplane, load on plane,
# fly-plane, unload at dest_airport, final transport_in_city to 'dest'
t1 = m.add_subtask(transport_in_city, m.parameter("package"), m.parameter("origin_airport"))
t2 = m.add_subtask(bring_airplane, m.parameter("plane"), m.parameter("origin_airport"))
t3 = m.add_subtask(load, m.parameter("package"), m.parameter("plane"), m.parameter("origin_airport"))
t4 = m.add_subtask(fly_plane, m.parameter("plane"), m.parameter("origin_airport"), m.parameter("dest_airport"))
t5 = m.add_subtask(unload, m.parameter("package"), m.parameter("plane"), m.parameter("dest_airport"))
t6 = m.add_subtask(transport_in_city, m.parameter("package"), m.parameter("dest"))
m.set_ordered(t1, t2, t3, t4, t5, t6)
pb.add_method(m)

# 5) transport-package(package, destination)
#    - A top-level task to move a package to its final location
transport_package: Task = pb.add_task("transport-package", package=Package, destination=PackageLoc)

# Method: same-city
m = Method("transport-package-same-city", package=Package, origin=Loc, dest=Loc)
m.set_task(transport_package, m.parameter("package"), m.parameter("dest"))
# The package must be at 'origin', and origin/dest are in the same city
m.add_precondition(Equals(loc(m.parameter("package")), m.parameter("origin")))
m.add_precondition(Equals(city(m.parameter("origin")), city(m.parameter("dest"))))
# Subtask: transport_in_city(package, dest)
t1 = m.add_subtask(transport_in_city, m.parameter("package"), m.parameter("dest"))
m.set_ordered(t1)
pb.add_method(m)

# Method: different-cities
m = Method("transport-package-different-cities", package=Package, origin=Loc, dest=Loc)
m.set_task(transport_package, m.parameter("package"), m.parameter("dest"))
# The package is at 'origin', which is in a different city from 'dest'
m.add_precondition(Equals(loc(m.parameter("package")), m.parameter("origin")))
m.add_precondition(Not(Equals(city(m.parameter("origin")), city(m.parameter("dest")))))
# Subtask: transport-between-cities(package, dest)
t1 = m.add_subtask(transport_between_cities, m.parameter("package"), m.parameter("dest"))
m.set_ordered(t1)
pb.add_method(m)

# Clone the problem and add the top-level tasks
pb_clone: Problem = pb.clone()
# Add tasks to send package1 -> loc2, then package2 -> loc1
t1 = pb_clone.task_network.add_subtask(transport_package(package1, loc2))
t2 = pb_clone.task_network.add_subtask(transport_package(package2, loc2))
pb_clone.task_network.set_ordered(t1, t2)

# Solve the problem
solve(pb_clone)
