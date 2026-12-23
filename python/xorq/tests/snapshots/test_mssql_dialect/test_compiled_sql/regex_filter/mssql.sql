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
  REGEXP_LIKE([t0].[s], '^ab') AND NOT REGEXP_LIKE([t0].[grp], 'x|y')
