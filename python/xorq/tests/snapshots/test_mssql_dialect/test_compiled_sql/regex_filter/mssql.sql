SELECT
  [t0].[id],
  [t0].[i32],
  [t0].[x],
  [t0].[dec],
  [t0].[s],
  [t0].[grp],
  IIF([t0].[flag] <> 0, 1, 0) AS [flag],
  [t0].[d],
  [t0].[ts],
  [t0].[b]
FROM [t] AS [t0]
WHERE
  REGEXP_LIKE([t0].[s], '^ab') AND IIF(REGEXP_LIKE([t0].[grp], 'x|y'), 1, 0) = 0
