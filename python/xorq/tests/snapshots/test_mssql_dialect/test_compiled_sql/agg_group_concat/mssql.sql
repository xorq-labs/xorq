SELECT
  [t0].[grp],
  STRING_AGG([t0].[s], ',') AS [ss]
FROM [t] AS [t0]
GROUP BY
  [t0].[grp]
