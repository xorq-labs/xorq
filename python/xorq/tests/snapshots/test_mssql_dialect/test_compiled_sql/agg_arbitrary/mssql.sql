SELECT
  [t1].[grp],
  [t1].[a],
  CASE WHEN [t1].[b] <> 0 THEN 1 WHEN NOT [t1].[b] <> 0 THEN 0 ELSE NULL END AS [b],
  [t1].[c]
FROM (
  SELECT
    [t0].[grp],
    MAX([t0].[s]) AS [a],
    MAX(CASE WHEN [t0].[flag] <> 0 THEN 1 WHEN NOT [t0].[flag] <> 0 THEN 0 ELSE NULL END) AS [b],
    MAX(IIF([t0].[flag] <> 0, [t0].[x], NULL)) AS [c]
  FROM [t] AS [t0]
  GROUP BY
    [t0].[grp]
) AS [t1]
