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
  CASE WHEN [t1].[a] <> 0 THEN 1 WHEN NOT [t1].[a] <> 0 THEN 0 ELSE NULL END AS [a],
  CASE WHEN [t1].[l] <> 0 THEN 1 WHEN NOT [t1].[l] <> 0 THEN 0 ELSE NULL END AS [l],
  [t1].[prev]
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
    MAX(CASE WHEN [t0].[flag] <> 0 THEN 1 WHEN NOT [t0].[flag] <> 0 THEN 0 ELSE NULL END) OVER (PARTITION BY [t0].[grp] ORDER BY (
      SELECT
        NULL
    )) AS [a],
    MIN(CASE WHEN [t0].[x] > 0 THEN 1 WHEN NOT [t0].[x] > 0 THEN 0 ELSE NULL END) OVER (PARTITION BY [t0].[grp] ORDER BY (
      SELECT
        NULL
    )) AS [l],
    LAG([t0].[x]) OVER (ORDER BY (
      SELECT
        NULL
    )) AS [prev]
  FROM [t] AS [t0]
) AS [t1]
