---- MODULE FunctionWitness ----
EXTENDS Naturals
VARIABLE x
First == [i \in {1053084} |-> 992636]
Second == [i \in {2491233} |-> 2902712]
Init == x = First
Next == x' = Second
FirstOnly == 1053084 \in DOMAIN x
====
