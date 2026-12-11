---- MODULE PairVotes ----
EXTENDS Integers
VARIABLE seen
A == {1, 2}
B == {0, 1}
V == {"red", "blue"}
Rows == [a \in A |-> {<<m.b, m.v>> : m \in {r \in seen : r.a = a}}]
Has(a, b, v) == <<b, v>> \in Rows[a]
First == [a |-> 1, b |-> 0, v |-> "red"]
Second == [a |-> 2, b |-> 0, v |-> "blue"]
Init == seen = {}
Next == IF seen = {} THEN seen' = {First} ELSE seen' = {First, Second}
Agreement == /\ DOMAIN Rows = A
             /\ \A a, c \in A, b \in B, v, w \in V :
                    (Has(a, b, v) /\ Has(c, b, w)) => v = w
====
