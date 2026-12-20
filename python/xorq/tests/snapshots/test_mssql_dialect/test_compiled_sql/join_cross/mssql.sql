SELECT
  [t4].[id],
  [t5].[v]
FROM (
  SELECT
    [t0].[id]
  FROM [t] AS [t0]
) AS [t4]
CROSS JOIN (
  SELECT
    [t1].[v]
  FROM [u] AS [t1]
) AS [t5]
