---------------------- MODULE GGpuSymmetrySmall ----------------------
EXTENDS TLC

CONSTANT Proc
VARIABLE owner

Perms == Permutations(Proc)

Init == owner \in Proc

Next == UNCHANGED owner

=============================================================================
