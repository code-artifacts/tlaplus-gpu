---- MODULE VisitedProbe ----
EXTENDS Integers

VARIABLE x

Init == x = 0
Bump == /\ x < 2
        /\ x' = x + 1
Toggle == x' = 1 - x
ToggleSpec == Init /\ [][Toggle]_x
ToggleFairSpec == ToggleSpec /\ WF_x(Toggle)

InitiallyFalse == x > 0
EventuallyFalse == x < 2
Nonnegative == x >= 0
Forward == [][x' >= x]_x
AlwaysZero == <>(x = 0)
EventuallyTwo == <>(x = 2)

ContentionInit == x \in 0..127
ContentionNext == (x < 128 /\ x' \in 128..767) \/ UNCHANGED x
ContentionInvariant == x \in 0..767
====
