SELECT
  [t2].[id],
  [t3].[v]
FROM [t] AS [t2]
FULL OUTER JOIN [u] AS [t3]
  ON [t2].[id] = [t3].[id]
