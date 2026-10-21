----------------------- MODULE CheckedAcceptance -----------------------
EXTENDS Naturals
VARIABLE x
vars == <<x>>
Init == x = 0
MultiInit == x \in {0, 1}
Next == x' = 1 - x
StopNext == /\ x = 0
            /\ x' = 1
StutterNext == x' = x
TypeOK == x \in {0, 1}
FailInvariant == x = 0
Monotonic == [] [x' >= x]_vars
EventuallyOne == <> (x = 1)
Spec == Init /\ [][Next]_vars
StutterSpec == Init /\ [][StutterNext]_vars
========================================================================
