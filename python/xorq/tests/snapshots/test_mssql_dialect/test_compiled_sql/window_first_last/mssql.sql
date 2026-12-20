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
  [t1].[b],
  [t1].[f],
  [t1].[lst]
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
    [t0].[b],
    FIRST_VALUE([t0].[x]) OVER (
      PARTITION BY [t0].[grp]
      ORDER BY CASE WHEN [t0].[ts] IS NULL THEN 1 ELSE 0 END, [t0].[ts] ASC
      ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
    ) AS [f],
    LAST_VALUE([t0].[x]) OVER (
      PARTITION BY [t0].[grp]
      ORDER BY CASE WHEN [t0].[ts] IS NULL THEN 1 ELSE 0 END, [t0].[ts] ASC
      ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
    ) AS [lst]
  FROM [t] AS [t0]
) AS [t1]
