---- MODULE GGpuWideActions ----
EXTENDS Integers
CONSTANTS LabelCount, GoalValue
VARIABLE x
Step(i) == /\ i \in 1..LabelCount
           /\ x' = 1 - x
Init == x = 0
Next == Step(1)
Spec == /\ Init /\ [][Next]_x
        /\ \A i \in 1..LabelCount : WF_x(Step(i))
        /\ SF_x(Next)
Goal == \A p \in 0..1 : (x = p) ~> (x = GoalValue)
====
