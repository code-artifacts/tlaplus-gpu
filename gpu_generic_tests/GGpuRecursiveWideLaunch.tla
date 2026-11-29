-------------------- MODULE GGpuRecursiveWideLaunch --------------------
EXTENDS Integers, TLC
CONSTANT Width
VARIABLES x, phase, ignored
vars == <<x, phase, ignored>>
RECURSIVE Keep(_, _)
Keep(n, a) == IF n = 0 THEN a ELSE Keep(n - 1, a)
Init == /\ x = 0 /\ phase = 0 /\ ignored = 0
Next ==
    \/ /\ phase = 0
       /\ x' \in (IF phase = 0 THEN 0..(Width - 1) ELSE {})
       /\ phase' = 1
       /\ ignored' = 0
    \/ /\ phase = 1
       /\ x' = Keep(2, x)
       /\ phase' = 2
       /\ ignored' \in {0, 1}
    \/ /\ phase = 2 /\ UNCHANGED vars
\* Fail only in the final source of a frontier wider than either launch cap.
\* CPU recursion terminates; the fixed GPU call-frame capacity must fail-stop.
FrameExhaustionNext ==
    IF phase = 1 /\ x = Width - 1
    THEN /\ x' = Keep(100, x) /\ phase' = 2 /\ ignored' = 0
    ELSE Next
View == <<x, phase>>
TypeInvariant == /\ x \in 0..(Width - 1) /\ phase \in 0..2 /\ ignored \in {0, 1}
SafetyInvariant == phase = 0 => x = 0
\* Keep full targets in the existing host sidecar for the independent oracle.
HostInvariant == PrintT(x) /\ x >= 0
=============================================================================
