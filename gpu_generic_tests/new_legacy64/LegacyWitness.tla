---- MODULE LegacyWitness ----
EXTENDS Naturals
VARIABLE x
First == <<71078, 1227, 44556, 60529>>
Second == <<102788, 91109, 131138, 83924>>
Init == x = First
Next == x' = Second
FirstOnly == x[1] = 71078
====
