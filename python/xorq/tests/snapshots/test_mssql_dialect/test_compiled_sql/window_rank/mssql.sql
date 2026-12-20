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
  [t1].[r],
  [t1].[dr]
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
    RANK() OVER (
      ORDER BY CASE WHEN [t0].[x] IS NULL THEN 1 ELSE 0 END, [t0].[x] ASC
      ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
    ) - 1 AS [r],
    DENSE_RANK() OVER (
      ORDER BY CASE WHEN [t0].[x] IS NULL THEN 1 ELSE 0 END, [t0].[x] ASC
      ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
    ) - 1 AS [dr]
  FROM [t] AS [t0]
) AS [t1]
