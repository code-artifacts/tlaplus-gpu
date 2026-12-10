---- MODULE LayoutWitness ----
EXTENDS Naturals
VARIABLE x
First == <<18913, 111892, 210005, 291989, 380407, 445759, 533495, 619940>>
Second == [i \in {100} |-> 2]
Init == x = First
Next == x' = Second
FirstOnly == 1 \in DOMAIN x
====
