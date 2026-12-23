SELECT
  DATEFROMPARTS([t0].[id], [t0].[i32], [t0].[i32]) AS [dd],
  TIMEFROMPARTS([t0].[i32], [t0].[i32], [t0].[i32], 0, 0) AS [tt],
  DATETIMEFROMPARTS([t0].[id], [t0].[i32], [t0].[i32], [t0].[i32], [t0].[i32], [t0].[i32], 0) AS [tsp],
  DATEADD(s, [t0].[id], '1970-01-01 00:00:00') AS [fromunix],
  SYSDATETIME() AS [now]
FROM [t] AS [t0]
