\ Model ex1_finite_optimal
\ LP format - for model browsing. Use MPS format to capture full model detail.
Maximize
  45 x1 + 30 x2 + 80 x3 + 95 x4 + 70 x5 + 110 x6 + 130 x7 + 120 x8
Subject To
 carpentry: 2 x1 + x2 + 4 x3 + 5 x4 + 3 x5 + 6 x6 + 7 x7 + 6 x8 <= 600
 finishing: x1 + x2 + 2 x3 + 3 x4 + 2 x5 + 3 x6 + 4 x7 + 4 x8 = 400
 contract_A: x1 + x2 >= 40
 contract_B: x3 + x4 >= 30
 bedroom_extra: x7 - x8 <= -5
 bedroom_ratio: - 2 x7 + x8 <= 10
 bedroom_market: x7 + x8 <= 30
Bounds
\ Note: variable lower bounds are 0 unless specified otherwise
End
