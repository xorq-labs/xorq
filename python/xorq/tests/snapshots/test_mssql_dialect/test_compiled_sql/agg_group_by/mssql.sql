SELECT
  [t0].[grp],
  COUNT_BIG(*) AS [n],
  SUM([t0].[x]) AS [total],
  COUNT_BIG(DISTINCT [t0].[id]) AS [uniq]
FROM [t] AS [t0]
GROUP BY
  [t0].[grp]
