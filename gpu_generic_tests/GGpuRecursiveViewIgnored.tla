---------------------- MODULE GGpuRecursiveViewIgnored ----------------------
EXTENDS Integers, FiniteSets
VARIABLES x, ignored
RECURSIVE Fact(_)
Fact(n) == IF n=0 THEN 1 ELSE n*Fact(n-1)
Init == /\ x=0 /\ ignored \in 0..1
Next == /\ x<3 /\ x'=x+1
        /\ ignored'=IF x=0 THEN Fact(ignored) ELSE Fact(x')
View == <<x>>
Invariant == /\ x \in 0..3 /\ ignored \in 0..6
Violation == ignored # 6
Spec == Init /\ [][Next]_<<x,ignored>> /\ WF_<<x,ignored>>(Next)
Eventually == <>(x=3)
=============================================================================
