SELECT
  [t0].[id],
  CASE WHEN [t0].[flag] <> 0 THEN 1 WHEN NOT [t0].[flag] <> 0 THEN 0 ELSE NULL END AS [flag]
FROM [t] AS [t0]
