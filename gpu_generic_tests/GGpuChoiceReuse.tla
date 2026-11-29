-------------------------- MODULE GGpuChoiceReuse --------------------------
EXTENDS Integers
VARIABLES x, y

Init == /\ x = 0
        /\ y = 0

F(value) == value * 2 + 1
G(choice, value) == choice + value

Next == \/ \E i \in 1..(IF x < 7 THEN 4 ELSE 0):
             /\ x' = F(x)
             /\ y' = G(i, x)
        \/ \E i \in 1..(x + 1):
             /\ i < 0
             /\ x' = (x + 1) \div (x - x)
             /\ y' = G(i, x)
        \/ \E i \in (x + 1)..x:
             /\ x' = (x + 1) \div (x - x)
             /\ y' = G(i, x)

Valid == /\ x \in {0, 1, 3, 7}
         /\ y \in 0..7
=============================================================================
