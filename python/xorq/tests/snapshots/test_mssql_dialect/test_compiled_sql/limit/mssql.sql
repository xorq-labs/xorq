SELECT
  [t1].[id],
  [t1].[i32],
  [t1].[x],
  [t1].[dec],
  [t1].[s],
  [t1].[grp],
  IIF([t1].[flag] <> 0, 1, 0) AS [flag],
  [t1].[d],
  [t1].[ts],
  [t1].[b]
FROM (
  SELECT
  TOP 10
    *
  FROM [t] AS [t0]
) AS [t1]
