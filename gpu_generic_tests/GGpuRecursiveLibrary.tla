------------------------- MODULE GGpuRecursiveLibrary -------------------------
EXTENDS Naturals
CONSTANT Offset
RECURSIVE AddOffset(_)
AddOffset(n) == IF n=0 THEN Offset ELSE AddOffset(n-1)+1
=============================================================================
