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
WHERE
  COALESCE([t0].[flag], 1) = 1
  AND COALESCE(
    [t0].[flag],
    CASE WHEN [t0].[x] > 0 THEN 1 WHEN NOT [t0].[x] > 0 THEN 0 ELSE NULL END
  ) = 1
