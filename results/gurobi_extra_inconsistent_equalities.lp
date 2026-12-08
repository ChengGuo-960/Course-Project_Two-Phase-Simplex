\ Model extra_inconsistent_equalities
\ LP format - for model browsing. Use MPS format to capture full model detail.
Minimize
  4 x1 + 6 x2 + 9 x3 + 5 x4 + 3 x5 + 4 x6 + 20 x7 + 26 x8
Subject To
 balance_plant1: x1 + x2 + x3 - x7 = 0
 balance_plant2: x4 + x5 + x6 - x8 = 0
 demand_wh1: x1 + x4 = 40
 demand_wh2: x2 + x5 = 50
 demand_wh3: x3 + x6 = 30
 total_output: x7 + x8 = 125
 raw_material: 3 x7 + 2 x8 <= 320
 workload_gap: x7 - x8 <= 20
Bounds
\ Note: variable lower bounds are 0 unless specified otherwise
End
