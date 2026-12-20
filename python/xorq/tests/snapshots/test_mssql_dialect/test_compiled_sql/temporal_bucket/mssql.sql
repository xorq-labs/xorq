SELECT
  DATE_BUCKET(minute, 15, [t0].[ts], CAST('1970-01-01' AS DATETIME2)) AS [bk]
FROM [t] AS [t0]
