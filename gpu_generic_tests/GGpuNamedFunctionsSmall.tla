---- MODULE GGpuNamedFunctionsSmall ----
EXTENDS Naturals, FiniteSets

VARIABLE x
vars == <<x>>

Scalar[i \in 0..x] == i + x
Matrix[i \in 0..x, j \in 0..1] == i + 2 * j + x
Tuples[<<i, j>> \in {<<0, 1>>, <<1, 0>>}] == i + 2 * j + x
After[i \in 0..x] == i + x'
Captured(k) == LET Local[i \in 0..x] == i + k + x IN Local[x]
Records == [floor : 0..1, direction : {"up", "down"}]
BoolScalar[i \in 0..x] == i = x
BoolMatrix[i \in 0..x, j \in 0..1] == i = x /\ j = 1
BoolScalarOK == /\ BoolScalar[x]
                /\ BoolScalar[0] = (x = 0)
BoolMatrixOK == /\ BoolMatrix[x, 1]
                /\ ~BoolMatrix[x, 0]
TupleBoolOK == /\ <<x = 0, x' = 2>>[1] = (x = 0)
               /\ <<x = 0, x' = 2>>[2] = (x' = 2)
ChooseOrderOK ==
    LET S == {x + 2} \cup {x}
        T == {x} \cup {x + 2}
    IN /\ (CHOOSE i \in S : TRUE) = x
       /\ (CHOOSE i \in T : TRUE) = x
       /\ (CHOOSE i \in S : i > x) = x + 2

ScalarOK == /\ DOMAIN Scalar = 0..x
            /\ Scalar[x] = 2 * x
MatrixOK == /\ Matrix[x, 1] = 2 * x + 2
            /\ Matrix[0, 0] = x
TupleOK == /\ Tuples[<<0, 1>>] = x + 2
           /\ Tuples[<<1, 0>>] = x + 1
CaptureOK == /\ Captured(3) = 2 * x + 3
             /\ Captured(7) = 2 * x + 7
             /\ Captured(x) = 3 * x
AfterOK == After[x] = x + x'
RecordOK == /\ Cardinality(Records) = 4
            /\ [floor |-> x, direction |-> "up"] \in Records

\* These predicates change truth value as the input states change. They catch
\* accidental constant folding and binding a function to the prototype state.
ScalarZero == Scalar[x] = 0
CapturedSeven == Captured(3) = 7
AfterZero == After[x] = 0

Init == x = 0
Next == /\ x < 2
        /\ x' = x + 1
        /\ ScalarOK /\ MatrixOK /\ TupleOK /\ CaptureOK /\ AfterOK
TypeOK == x \in 0..2
====
