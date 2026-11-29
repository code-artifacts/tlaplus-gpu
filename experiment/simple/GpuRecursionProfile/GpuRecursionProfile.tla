------------------------ MODULE GpuRecursionProfile ------------------------
EXTENDS Integers
VARIABLE x
RECURSIVE Tail(_)
Tail(n) == IF n = 0 THEN x ELSE Tail(n - 1)
RECURSIVE Direct(_)
Direct(n) == IF n = 0 THEN x ELSE 1 + Direct(n - 1)
RECURSIVE MutualA(_), MutualB(_)
MutualA(n) == IF n = 0 THEN x ELSE MutualB(n - 1)
MutualB(n) == IF n = 0 THEN x ELSE MutualA(n - 1)
RECURSIVE Two(_, _)
Two(n, a) == IF n = 0 THEN a ELSE Two(n - 1, a)
RECURSIVE Four(_, _, _, _)
Four(n, a, b, c) == IF n = 0 THEN a + b + c ELSE Four(n - 1, a, b, c)
RECURSIVE Lazy(_, _, _, _)
Lazy(n, a, b, c) == IF n = 0 THEN x ELSE Lazy(n - 1, a, b, c)
RECURSIVE Composite(_)
Composite(n) == IF n = 0 THEN [value |-> x]
                ELSE [value |-> Composite(n - 1).value + 1]
PlainOK == x = x
TailOK == Tail(x) = x
DirectOK == Direct(x) = 2 * x
MutualOK == MutualA(x) = x
TwoOK == Two(x, x) = x
FourOK == Four(x, x, x, x) = 3 * x
LazyOK == Lazy(x, 1 \div 0, 1 \div 0, 1 \div 0) = x
CompositeOK == Composite(x) = [value |-> 2 * x]
Init == x = 0
Next == UNCHANGED x
=============================================================================
