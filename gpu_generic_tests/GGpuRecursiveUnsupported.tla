---------------------- MODULE GGpuRecursiveUnsupported ----------------------
EXTENDS Integers
VARIABLE x
RECURSIVE ActionRec(_)
ActionRec(n) == IF n=0 THEN x'=x ELSE ActionRec(n-1)
Init == x=0
Next == ActionRec(2)
=============================================================================
