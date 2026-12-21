# Audit scripts

These scripts measured the **pre-fix** code. Run them at commit `0716485` or earlier. On
later commits the residual's advection sign is already corrected, so `resid.py` and
`e4.py`, which flip that sign to compare the two versions, would give misleading output.
