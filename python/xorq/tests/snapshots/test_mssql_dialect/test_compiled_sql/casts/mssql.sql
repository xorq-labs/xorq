SELECT
  CAST([t0].[id] AS VARCHAR(max)) AS [a],
  CAST([t0].[x] AS INTEGER) AS [b],
  CAST([t0].[s] AS FLOAT) AS [c],
  CAST([t0].[ts] AS DATE) AS [dd],
  DATEADD(s, [t0].[id], '1970-01-01 00:00:00') AS [e],
  CAST([t0].[x] AS NUMERIC(10, 2)) AS [f],
  IIF([t0].[id] <> 0, 1, 0) AS [g]
FROM [t] AS [t0]
