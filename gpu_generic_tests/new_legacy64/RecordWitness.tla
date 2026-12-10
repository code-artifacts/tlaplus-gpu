---- MODULE RecordWitness ----
EXTENDS Naturals
VARIABLE x
First == [field381659 |-> 818603]
Second == [field3549727 |-> 2541672]
Init == x = First
Next == x' = Second
FirstOnly == "field381659" \in DOMAIN x
====
