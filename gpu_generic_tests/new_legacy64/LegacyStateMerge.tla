---- MODULE LegacyStateMerge ----
EXTENDS Naturals
VARIABLES a, b, c, d
Init == a = 8680 /\ b = 50047 /\ c = 14367 /\ d = 57390
Next == a' = 113126 /\ b' = 134513 /\ c' = 159327 /\ d' = 90094
FirstOnly == a = 8680 /\ b = 50047 /\ c = 14367 /\ d = 57390
====
