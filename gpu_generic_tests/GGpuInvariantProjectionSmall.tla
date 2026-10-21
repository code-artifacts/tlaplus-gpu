---- MODULE GGpuInvariantProjectionSmall ----
EXTENDS Integers, Sequences, TLC

VARIABLES x, y

Init == x = 0 /\ y = 0
Next == UNCHANGED <<x, y>>

Helper(n) == n < 10
Projected == Helper(x)
Arithmetic == x + 1 > 0
Partial == 1 \div x > 0
LevelDependent == TLCGet("level") > 0 /\ x >= 0
Printing == PrintT(x) /\ x >= 0
Randomized == RandomElement({0, 1}) = x
HigherOrderPrinting ==
    LET Apply(P(_)) == P(x)
    IN Apply(LAMBDA n: PrintT(n))
Structured == x = x

====
