---- MODULE GGpuUnifiedSmall ----
EXTENDS Integers, TLC
CONSTANT Members
VARIABLES x, owner
vars == <<x, owner>>
Init == /\ x = 0 /\ owner \in Members
Next == /\ x < 2 /\ x' = x + 1 /\ UNCHANGED owner
Spec == Init /\ [][Next]_vars
Symmetry == Permutations(Members)
DeviceInvariant == x <= 2
HostInvariant == PrintT(x) /\ x <= 2
HostStep == [][PrintT(x') /\ x' <= 2]_vars
Eventually == <>(x = 2)
HostEventually == <>(PrintT(x) /\ x = 2)
HostReject == PrintT(x) /\ x < 2
DeviceReject == x < 2
====
