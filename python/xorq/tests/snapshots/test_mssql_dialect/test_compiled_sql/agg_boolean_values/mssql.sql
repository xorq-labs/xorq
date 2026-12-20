SELECT
  [t1].[p],
  [t1].[mx],
  [t1].[mn],
  [t1].[m],
  [t1].[s]
FROM (
  SELECT
    CASE WHEN [t0].[x] > 1 THEN 1 WHEN NOT [t0].[x] > 1 THEN 0 ELSE NULL END AS [p],
    MAX(CAST([t0].[flag] AS INTEGER)) AS [mx],
    MIN(CASE WHEN [t0].[x] > 0 THEN 1 WHEN NOT [t0].[x] > 0 THEN 0 ELSE NULL END) AS [mn],
    AVG(CAST([t0].[flag] AS FLOAT)) AS [m],
    SUM(CAST([t0].[flag] AS BIGINT)) AS [s]
  FROM [t] AS [t0]
  GROUP BY
    CASE WHEN [t0].[x] > 1 THEN 1 WHEN NOT [t0].[x] > 1 THEN 0 ELSE NULL END
) AS [t1]
ORDER BY
  CASE WHEN [t1].[p] IS NULL THEN 1 ELSE 0 END, [t1].[p] ASC
