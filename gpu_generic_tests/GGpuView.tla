------------------------------ MODULE GGpuView ------------------------------
EXTENDS Naturals, FiniteSets, TLC
CONSTANT Nodes
VARIABLES a, hidden, z
vars == <<a, hidden, z>>
Init == /\ a = 0 /\ hidden = 0 /\ z = 2
ManyInit == /\ a = 0 /\ hidden \in 0..1 /\ z = 2
Move == /\ a < 2 /\ a' = a + 1 /\ hidden' = 1 - hidden /\ UNCHANGED z
Next == Move \/ UNCHANGED vars
Spec == Init /\ [][Next]_vars /\ WF_vars(Move)
SpecSF == Init /\ [][Next]_vars /\ SF_vars(Move)
TypeOK == /\ a \in 0..2 /\ hidden \in 0..1 /\ z = 2
Bad == a < 2
HiddenOK == hidden = a % 2
HiddenZero == hidden = 0
HiddenStep == /\ a < 2 /\ a' = a + 1 /\ hidden' = 1 /\ UNCHANGED z
IndependentStep == /\ a < 2 /\ a' = a + 1 /\ UNCHANGED <<hidden, z>>
ManyNext == /\ a < 2 /\ a' = a + 1 /\ hidden' \in 0..31 /\ UNCHANGED z
ManySpec == Init /\ [][ManyNext]_vars /\ WF_vars(ManyNext)
WideType == /\ a \in 0..2 /\ hidden \in 0..31 /\ z = 2
RECURSIVE Count(_)
Count(n) == IF n = 0 THEN 0 ELSE 1 + Count(n - 1)
HostOK == Count(hidden) = hidden
HostHiddenZero == Count(hidden) = 0
HostDone == <>(Count(a) = 2)
Done == <>(a = 2)
Wrong == <>(a = 3)
Tableau == (<>(a = 1)) /\ (<>(a = 2))
Projection == <<a, z>>
Reverse == <<z, a>>
Scalar == a
ZOnly == z
Constant == 42
Empty == IF a >= 0 THEN <<>> ELSE <<>>
Boolean == a < z
Computed == <<a + 1, z>>
Conditional == IF a < 1 THEN <<z, a>> ELSE <<a, z>>
Alias(p) == <<p, z>>
Lexical == LET p == a IN Alias(p)
Structured == LET pack(p) == [k |-> p, seq |-> <<z, p>>, set |-> {p, z}]
              IN pack(a)
LocalAssign(value, result) == result = value
Inner == INSTANCE GGpuViewBindings WITH Apply <- LocalAssign, x <- a, ignored <- hidden
InstanceView == Inner!View
Symmetry == Permutations(Nodes)
=============================================================================
