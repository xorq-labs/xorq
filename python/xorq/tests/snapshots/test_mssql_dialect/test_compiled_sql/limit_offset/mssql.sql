SELECT
  [t2].[id],
  [t2].[i32],
  [t2].[x],
  [t2].[dec],
  [t2].[s],
  [t2].[grp],
  CASE WHEN [t2].[flag] <> 0 THEN 1 WHEN NOT [t2].[flag] <> 0 THEN 0 ELSE NULL END AS [flag],
  [t2].[d],
  [t2].[ts],
  [t2].[b]
FROM (
  SELECT
    [t0].[id],
    [t0].[i32],
    [t0].[x],
    [t0].[dec],
    [t0].[s],
    [t0].[grp],
    [t0].[flag],
    [t0].[d],
    [t0].[ts],
    [t0].[b]
  FROM [t] AS [t0]
  ORDER BY
    CASE WHEN [t0].[id] IS NULL THEN 1 ELSE 0 END, [t0].[id] ASC
  OFFSET 10 ROWS
  FETCH FIRST 5 ROWS ONLY
) AS [t2]
