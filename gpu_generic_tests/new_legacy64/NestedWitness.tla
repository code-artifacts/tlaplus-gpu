---- MODULE NestedWitness ----
EXTENDS Naturals
VARIABLE x
First == [phase |-> 0, payload |-> <<71078, 1227, 44556, 60529>>]
Second == [phase |-> 0, payload |-> <<102788, 91109, 131138, 83924>>]
Init == x = First
Next == x' = Second
FirstOnly == x.payload[1] = 71078
====
