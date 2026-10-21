---------------- MODULE GpuSafetyInvariantDomains ----------------
EXTENDS Integers
VARIABLE x
Init == x = [a |-> [n |-> 1]]
Next == UNCHANGED x
Spec == Init /\ [][Next]_x
ConstantType == x \in [a : [n : 0..2]]
DynamicType == x \in [a : [n : 0..x.a.n]]
FunctionType == x \in [{"a"} -> [n : 0..2]]
RangeType(R) == x \in [a : [n : R]]
LocalType == \A r \in {0..x.a.n} : RangeType(r)
====
