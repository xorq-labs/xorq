SELECT
  [t0].[grp],
  COUNT(*) AS [n],
  SUM([t0].[x]) AS [total],
  COUNT(DISTINCT [t0].[id]) AS [uniq]
FROM [t] AS [t0]
GROUP BY
  [t0].[grp]
