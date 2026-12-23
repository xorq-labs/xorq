SELECT
  CAST([t0].[id] AS VARCHAR(max)) AS [a],
  CAST([t0].[x] AS INTEGER) AS [b],
  CAST([t0].[s] AS FLOAT) AS [c],
  FORMAT(CAST([t0].[x] AS FLOAT), 'R') AS [fs],
  CAST([t0].[ts] AS DATE) AS [dd],
  DATEADD(s, [t0].[id], '1970-01-01 00:00:00') AS [e],
  CAST([t0].[x] AS NUMERIC(10, 2)) AS [f],
  CASE WHEN [t0].[id] <> 0 THEN 1 WHEN NOT [t0].[id] <> 0 THEN 0 ELSE NULL END AS [g]
FROM [t] AS [t0]
