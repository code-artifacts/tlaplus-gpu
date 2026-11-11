------------------------ MODULE GGpuRepairCapacity ------------------------
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' \in 1..2048
TypeOK == x \in 0..2048
=============================================================================
