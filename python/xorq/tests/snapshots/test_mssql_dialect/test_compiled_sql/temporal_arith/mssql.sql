SELECT
  DATEADD(DAY, CAST('3' AS BIGINT), [t0].[ts]) AS [later],
  DATEADD(MONTH, -CAST('1' AS BIGINT), [t0].[d]) AS [earlier],
  DATEDIFF(DAY, CAST(CAST([t0].[ts] AS DATE) AS DATETIME2), CAST([t0].[d] AS DATETIME2)) AS [delta]
FROM [t] AS [t0]
