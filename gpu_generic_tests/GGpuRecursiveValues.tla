--------------------------- MODULE GGpuRecursiveValues ---------------------------
EXTENDS Integers, Sequences, FiniteSets
VARIABLE x
Instance == INSTANCE GGpuRecursiveLibrary WITH Offset <- x
InstanceOK == Instance!AddOffset(2)=x+2
RECURSIVE FibPair(_,_,_)
FibPair(n,a,b) == IF n = 0 THEN <<a,b>> ELSE FibPair(n-1,b,a+b)
RECURSIVE Fact(_)
Fact(n) == IF n = 0 THEN 1 ELSE n * Fact(n-1)
RECURSIVE Even(_), Odd(_)
Even(n) == IF n = 0 THEN TRUE ELSE Odd(n-1)
Odd(n) == IF n = 0 THEN FALSE ELSE Even(n-1)
RECURSIVE Ignore(_,_)
Ignore(n,bad) == IF n = 0 THEN 7 ELSE Ignore(n-1,bad)
RECURSIVE Branch(_,_)
Branch(n,bad) == IF n = 0 THEN 9 ELSE IF n = 1 THEN Branch(0,bad) ELSE bad
RECURSIVE Collection(_)
Collection(n) == IF n = 0 THEN {} ELSE Collection(n-1) \cup {n}
RECURSIVE Records(_)
Records(n) == IF n = 0 THEN [v |-> 0] ELSE [v |-> Records(n-1).v+1]
RECURSIVE Function(_)
Function(n) == IF n = 0 THEN [i \in 1..2 |-> i] ELSE [i \in 1..2 |-> Function(n-1)[i]+1]
RECURSIVE Quant(_)
Quant(n) == IF n = 0 THEN 0 ELSE Cardinality({i \in 1..n : Even(i)}) + Quant(n-1)
RECURSIVE TailLong(_)
TailLong(n) == IF n=0 THEN 0 ELSE TailLong(n-1)
TailLongOK == TailLong(100)=0
RECURSIVE Deep(_)
Deep(n) == IF n = 0 THEN 0 ELSE 1+Deep(n-1)
RECURSIVE ChooseRec(_)
ChooseRec(n) == IF n = 0 THEN 0 ELSE CHOOSE i \in 0..n : i = ChooseRec(n-1)
Local(n) == LET RECURSIVE R(_)
               R(k) == IF k = 0 THEN n ELSE R(k-1)
           IN R(2)
TailOK == FibPair(x,1,2) = CASE x=0 -> <<1,2>> [] x=1 -> <<2,3>> [] x=2 -> <<3,5>> [] OTHER -> <<5,8>>
FactOK == Fact(x) = CASE x=0 -> 1 [] x=1 -> 1 [] x=2 -> 2 [] OTHER -> 6
MutualOK == Even(x) = (x % 2 = 0)
LazyOK == /\ Ignore(x,1 \div 0)=7 /\ Branch(1,1 \div 0)=9
ValuesOK == /\ Collection(x) = 1..x /\ Records(x) = [v |-> x]
            /\ Function(x) = [i \in 1..2 |-> i+x]
LocalOK == Local(x) = x
QuantOK == Quant(x) = CASE x=0 -> 0 [] x=1 -> 0 [] x=2 -> 1 [] OTHER -> 2
ChooseOK == ChooseRec(x) = 0
NextOK == Fact(x') = CASE x'=0 -> 1 [] x'=1 -> 1 [] x'=2 -> 2 [] OTHER -> 6
NestedOK == \A i \in 0..3 : Local(i) = i /\ Ignore(i,1 \div 0)=7
DeepOK == Deep(80)=80
RECURSIVE Chain(_,_)
Chain(ledger, hash) ==
    LET signedBlock == ledger[hash]
        block == signedBlock.block
    IN IF block.kind=0 THEN block.owner ELSE Chain(ledger, block.previous)
ChainWrapper(ledger, block) == Chain(ledger, block.previous)
ChainOK ==
    LET ledger == [h \in 1..3 |->
                      [block |-> [kind |-> IF h=1 THEN 0 ELSE 1,
                                  owner |-> x, previous |-> IF h=1 THEN 1 ELSE h-1]]]
    IN \A block \in {[previous |-> 2], [previous |-> 3]} : ChainWrapper(ledger,block)=x
Init == x=0
Next == /\ x < 3 /\ x'=IF Even(x) THEN x+1 ELSE Fact(x+1)
Invariant == /\ TailOK /\ FactOK /\ MutualOK /\ LazyOK /\ ValuesOK /\ LocalOK /\ QuantOK /\ ChooseOK
View == <<x>>
RecView == <<Fact(x)>>
Spec == Init /\ [][Next]_x /\ WF_x(Next)
Eventually == <>(x=3)
FalseEventually == <>(x=4)
Violation == x<3
=================================================================================
