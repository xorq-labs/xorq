SELECT
  IIF([t0].[x] > 0, 'pos', 'neg') AS [c1],
  CASE [t0].[grp] WHEN 'a' THEN 1 WHEN 'b' THEN 2 ELSE 0 END AS [c2],
  COALESCE([t0].[s], 'none') AS [c3],
  COALESCE([t0].[s], 'zz') AS [c4],
  NULLIF([t0].[x], 0) AS [c5],
  CASE WHEN [t0].[s] IS NULL THEN 1 WHEN NOT [t0].[s] IS NULL THEN 0 ELSE NULL END AS [c6]
FROM [t] AS [t0]
