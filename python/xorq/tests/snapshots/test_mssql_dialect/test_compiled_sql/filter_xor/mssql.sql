SELECT
  [t0].[id],
  [t0].[i32],
  [t0].[x],
  [t0].[dec],
  [t0].[s],
  [t0].[grp],
  CASE WHEN [t0].[flag] <> 0 THEN 1 WHEN NOT [t0].[flag] <> 0 THEN 0 ELSE NULL END AS [flag],
  [t0].[d],
  [t0].[ts],
  [t0].[b]
FROM [t] AS [t0]
WHERE
  (
    [t0].[flag] <> 0 OR [t0].[x] > 0
  )
  AND NOT (
    [t0].[flag] <> 0 AND [t0].[x] > 0
  )
