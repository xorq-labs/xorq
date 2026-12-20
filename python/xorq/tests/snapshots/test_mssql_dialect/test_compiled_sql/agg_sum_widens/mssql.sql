SELECT
  SUM(CAST([t0].[i32] AS BIGINT)) AS [si],
  SUM([t0].[id]) AS [sl],
  SUM(IIF([t0].[flag] <> 0, CAST([t0].[i32] AS BIGINT), NULL)) AS [sw]
FROM [t] AS [t0]
