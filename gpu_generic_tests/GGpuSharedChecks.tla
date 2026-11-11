---- MODULE GGpuSharedChecks ----
EXTENDS Integers, TLC
VARIABLE x
vars == <<x>>
Init == x = 0
Next == \/ /\ x = 0 /\ x' \in {1, 2}
        \/ /\ x \in {1, 2} /\ x' = 0
Spec == Init /\ [][Next]_vars
FairSpec == Spec /\ WF_vars(Next)
DeviceInvariant == x \in 0..2
HostReject == PrintT(x) /\ x = 0
GpuStep == [][x' >= x]_x
HostStep == [][PrintT(x') /\ x' >= x]_x
Recurrent == []<>(x = 0)
====
