\ Model extra_beale
\ LP format - for model browsing. Use MPS format to capture full model detail.
Minimize
  - 0.75 x4 + 20 x5 - 0.5 x6 + 6 x7
Subject To
 row1: x1 + 0.25 x4 - 8 x5 - x6 + 9 x7 = 0
 row2: x2 + 0.5 x4 - 12 x5 - 0.5 x6 + 3 x7 = 0
 row3: x3 + x6 = 1
Bounds
\ Note: variable lower bounds are 0 unless specified otherwise
End
