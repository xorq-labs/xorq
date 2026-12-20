SELECT
  [t1].[id] AS [ident],
  [t1].[i32],
  [t1].[x],
  [t1].[dec],
  [t1].[s],
  [t1].[grp],
  CASE WHEN [t1].[flag] <> 0 THEN 1 WHEN NOT [t1].[flag] <> 0 THEN 0 ELSE NULL END AS [flag],
  [t1].[d]
FROM (
  SELECT
    [t0].[id],
    [t0].[i32],
    [t0].[x],
    [t0].[dec],
    [t0].[s],
    [t0].[grp],
    [t0].[flag],
    [t0].[d]
  FROM [t] AS [t0]
) AS [t1]
