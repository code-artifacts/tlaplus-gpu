--------------------- MODULE GGpuFairnessLabelsSmall ---------------------
EXTENDS Naturals
VARIABLES x, y
vars == <<x, y>>
Init == /\ x = 1 /\ y = 0

Move(i) == /\ x = i
           /\ x' = IF i = 2 THEN 1 ELSE i + 1
           /\ UNCHANGED y
Next == \E i \in 1..2 : Move(i)
TouchY == /\ y' = (IF y = 0 THEN 1 ELSE 0)
          /\ UNCHANGED x

CoveredSpec == /\ Init /\ [][Next]_vars
               /\ WF_vars((y = 0) /\ Move(1))
               /\ WF_vars((y = 0) /\ Move(2))
UnionSpec == /\ Init /\ [][Next]_vars
             /\ WF_vars(((y = 0) /\ Move(1)) \/ ((y = 0) /\ Move(2)))
OutsideSpec == /\ Init /\ [][Next]_vars /\ WF_vars(Move(3))
MixedUnionSpec == /\ Init /\ [][Next]_vars /\ WF_vars(Move(1) \/ Move(3))
GuardedSpec == /\ Init /\ [][(y = 0) /\ Next]_vars /\ WF_vars(Move(1))
DifferentBindingSpec == /\ Init /\ [][Move(1)]_vars /\ WF_vars(Move(2))
DiamondSpec == /\ Init /\ [][TouchY]_vars /\ WF_vars(TouchY)

Recurrent == (x = 1) ~> (x = 2)
DiamondDisabled == (x = 1) ~> (~ENABLED <<TouchY>>_x)
WholeChangedEnabled == (y = 0) ~> (ENABLED <<TouchY>>_vars)
=============================================================================
