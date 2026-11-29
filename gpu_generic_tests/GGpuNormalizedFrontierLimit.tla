---- MODULE GGpuNormalizedFrontierLimit ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = [j \in 1..16 |-> [i \in 1..32 |-> i + j + x]]
====
