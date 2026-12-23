SELECT
  COUNT_BIG(*) AS [n],
  SUM([t0].[x]) AS [total],
  AVG([t0].[x]) AS [avg],
  MIN([t0].[x]) AS [lo],
  MAX([t0].[x]) AS [hi]
FROM [t] AS [t0]
