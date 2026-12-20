SELECT
  [t1].[id],
  [t1].[i32],
  [t1].[x],
  [t1].[dec],
  [t1].[s],
  [t1].[grp],
  CASE WHEN [t1].[flag] <> 0 THEN 1 WHEN NOT [t1].[flag] <> 0 THEN 0 ELSE NULL END AS [flag],
  [t1].[d],
  [t1].[ts],
  [t1].[b]
FROM (
  SELECT
  TOP 10
    *
  FROM [t] AS [t0]
) AS [t1]
