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
  [t0].[s] LIKE 'a%' AND [t0].[s] LIKE CONCAT('p', '%')
