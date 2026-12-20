SELECT
  [t1].[grp],
  [t1].[total]
FROM (
  SELECT
    [t0].[grp],
    SUM([t0].[x]) AS [total],
    COUNT_BIG(*) AS [CountStar(t)]
  FROM [t] AS [t0]
  GROUP BY
    [t0].[grp]
) AS [t1]
WHERE
  [t1].[CountStar(t)] > 1
