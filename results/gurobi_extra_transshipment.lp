\ Model extra_transshipment
\ LP format - for model browsing. Use MPS format to capture full model detail.
Minimize
  4 x1 + 6 x2 + 5 x3 + 3 x4 + 2 x5 + 4 x6 + 3 x7 + 5 x8
Subject To
 node_plant1: x1 + x2 = 70
 node_plant2: x3 + x4 = 50
 node_depot1: - x1 - x3 + x5 + x6 = 0
 node_depot2: - x2 - x4 + x7 + x8 = 0
 node_cust1: - x5 = -50
 node_cust2: - x6 - x7 = -40
 node_cust3: - x8 = -30
 cap_depot1: x1 + x3 <= 50
Bounds
\ Note: variable lower bounds are 0 unless specified otherwise
End
