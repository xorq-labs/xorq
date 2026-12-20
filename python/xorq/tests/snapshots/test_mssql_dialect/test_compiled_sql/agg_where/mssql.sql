SELECT
  [t0].[grp],
  SUM(IIF([t0].[flag] <> 0, 1, 0)) AS [n],
  SUM(IIF([t0].[x] > 0, [t0].[x], NULL)) AS [total],
  COUNT_BIG(DISTINCT IIF([t0].[flag] <> 0, [t0].[id], NULL)) AS [uniq]
FROM [t] AS [t0]
GROUP BY
  [t0].[grp]
