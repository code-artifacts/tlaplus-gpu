-------------------- MODULE GGpuRecursiveLaunchLanes --------------------
EXTENDS Integers, TLC
VARIABLES x, phase, ignored
vars == <<x, phase, ignored>>
RECURSIVE Keep(_, _)
Keep(n, a) == IF n = 0 THEN a ELSE Keep(n - 1, a)
Init == /\ x = 0 /\ phase = 0 /\ ignored = 0
Next ==
    \/ /\ phase = 0
       /\ x' \in 0..8999
       /\ phase' = 1
       /\ ignored' = 0
    \/ /\ phase = 1
       /\ x' = Keep(2, x)
       /\ phase' = 2
       /\ ignored' \in {0, 1}
    \/ /\ phase = 2 /\ UNCHANGED vars
View == <<x, phase>>
TypeInvariant == /\ x \in 0..8999 /\ phase \in 0..2 /\ ignored \in {0, 1}
SafetyInvariant == phase = 0 => x = 0
\* Exercise the existing full-edge host sidecar for an independent CPU oracle.
HostInvariant == PrintT(x) /\ x >= 0
=============================================================================
