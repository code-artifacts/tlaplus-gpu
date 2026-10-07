-------------------- MODULE GGpuSemanticChecksSmall --------------------
EXTENDS Naturals

VARIABLE x

vars == <<x>>

Init == x = 0

Step ==
    /\ x = 0
    /\ x' = 1

Next == Step

BadAction == x' = x

BadActionProperty == [][BadAction]_vars

=============================================================================
