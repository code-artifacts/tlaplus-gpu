------------------------- MODULE GGpuRecursiveCapacity -------------------------
EXTENDS Integers
VARIABLE x
RECURSIVE Deep(_)
Deep(n) == IF n=0 THEN 0 ELSE 1+Deep(n-1)
Init == x=0
Next == /\ x=0 /\ x' \in 1..2
        /\ IF x'=1 THEN TRUE ELSE Deep(80)=80
Invariant == x \in 0..2
=============================================================================
