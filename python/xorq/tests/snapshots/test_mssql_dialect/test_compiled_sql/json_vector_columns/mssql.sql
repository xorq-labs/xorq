SELECT
  [t0].[id],
  [t0].[j],
  [t0].[v],
  CAST([t0].[s] AS JSON) AS [js]
FROM [docs] AS [t0]
WHERE
  [t0].[j] IS NOT NULL
