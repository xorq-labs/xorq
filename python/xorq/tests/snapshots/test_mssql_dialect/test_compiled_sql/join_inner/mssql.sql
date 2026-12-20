SELECT
  [t2].[id],
  [t2].[s],
  [t3].[v]
FROM [t] AS [t2]
INNER JOIN [u] AS [t3]
  ON [t2].[id] = [t3].[id]
