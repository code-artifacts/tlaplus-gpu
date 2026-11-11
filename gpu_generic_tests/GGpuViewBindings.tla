-------------------------- MODULE GGpuViewBindings --------------------------
EXTENDS Naturals
CONSTANT Apply(_, _)
VARIABLES x, ignored
Init == /\ x = 0 /\ ignored = 0
Assign(value, result) == result = value
Step(bound) == \E i \in 1..bound :
    /\ x < 2
    /\ Apply(x + i, x')
    /\ ignored' = ignored + 1
Next == Step(1)
View == LET pair(v) == <<v, 42>> IN pair(x)
TypeOK == /\ x \in 0..2 /\ ignored = x
RECURSIVE CountDown(_)
CountDown(n) == IF n = 0 THEN 0 ELSE CountDown(n - 1)
RecursiveNext == /\ x' = CountDown(x) /\ UNCHANGED ignored
=============================================================================
