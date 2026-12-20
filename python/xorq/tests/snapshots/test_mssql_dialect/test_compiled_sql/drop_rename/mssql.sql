SELECT
  [t1].[id] AS [ident],
  [t1].[i32],
  [t1].[x],
  [t1].[dec],
  [t1].[s],
  [t1].[grp],
  IIF([t1].[flag] <> 0, 1, 0) AS [flag],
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
