SELECT
  [t0].[id],
  (
    [t0].[x] * 2
  ) + 1 AS [y],
  CAST([t0].[id] % 3 AS INTEGER) AS [z],
  -(
    [t0].[x]
  ) AS [neg]
FROM [t] AS [t0]
