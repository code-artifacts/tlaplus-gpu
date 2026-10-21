---- MODULE GGpuSemanticSpecializationGuard ----
EXTENDS Naturals, FiniteSets, Sequences
VARIABLE x
SetToSeq(S) == <<>>
Init == x = <<>>
Next == x' = SetToSeq({1, 2})
====
