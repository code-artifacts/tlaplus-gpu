------------------------ MODULE GGpuPrimedLazyFilters ------------------------
EXTENDS Integers
VARIABLES x, y
RECURSIVE Fact(_)
Fact(n) == IF n=0 THEN 1 ELSE n*Fact(n-1)
Plain(expected) == LET actual == expected IN actual+0=x+1
Recursive(expected) == Fact(expected)=Fact(x+1)
Init == /\ x=0 /\ y=0
PlainNext == /\ x<3 /\ y'=x+1 /\ Plain(y') /\ x'=y'
RecursiveNext == /\ PlainNext /\ Recursive(y')
Next == RecursiveNext
Invariant == x=y /\ x \in 0..3
=============================================================================
