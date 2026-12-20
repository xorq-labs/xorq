SELECT
  ABS([t0].[x]) AS [ab],
  CAST(CEILING([t0].[x]) AS BIGINT) AS [ce],
  CAST(FLOOR([t0].[x]) AS BIGINT) AS [fl],
  CAST(ROUND([t0].[x], 0) AS BIGINT) AS [r0],
  ROUND([t0].[x], 2) AS [r2],
  LOG([t0].[x]) AS [ln],
  LOG([t0].[x], 2) AS [lg2],
  LOG([t0].[x], 10) AS [lg10],
  LOG([t0].[x], 3) AS [lgb],
  SQRT([t0].[x]) AS [sq],
  POWER([t0].[x], 2) AS [pw],
  EXP([t0].[x]) AS [ex],
  SIGN([t0].[x]) AS [sg],
  ATN2([t0].[x], [t0].[x]) AS [at2],
  [t0].[id] % 7 AS [md],
  CAST(FLOOR(CAST([t0].[id] AS FLOAT) / 2) AS BIGINT) AS [fd]
FROM [t] AS [t0]
