----------------------- MODULE GGpuRecursiveBoundRecords -----------------------
EXTENDS Integers
VARIABLES ledger, received, y
RECURSIVE Owner(_,_)
Owner(l, h) == LET signedBlock == l[h]
                  block == signedBlock.block
              IN IF block.kind=0 THEN block.owner ELSE Owner(l,block.previous)
Valid(l, b) == Owner(l,b.previous)=0
Init == /\ ledger=[h \in 1..3 |->
                      [block |-> [kind |-> IF h=1 THEN 0 ELSE 1,
                                  owner |-> 0, previous |-> IF h=1 THEN 1 ELSE h-1]]]
        /\ received={[previous |-> 2, v |-> 1], [previous |-> 3, v |-> 2]}
        /\ y=0
Process(block) == /\ Valid(ledger,block)
                  /\ y'=block.v
                  /\ received'=received \ {block}
                  /\ UNCHANGED ledger
Next == \E block \in received : Process(block)
Invariant == y \in 0..2
=============================================================================
