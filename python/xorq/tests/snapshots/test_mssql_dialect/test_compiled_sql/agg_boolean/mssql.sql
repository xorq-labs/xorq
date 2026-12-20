SELECT
  [t1].[grp],
  CASE WHEN [t1].[any_] <> 0 THEN 1 WHEN NOT [t1].[any_] <> 0 THEN 0 ELSE NULL END AS [any_],
  CASE WHEN [t1].[all_] <> 0 THEN 1 WHEN NOT [t1].[all_] <> 0 THEN 0 ELSE NULL END AS [all_],
  [t1].[nflag]
FROM (
  SELECT
    [t0].[grp],
    MAX(CASE WHEN [t0].[flag] <> 0 THEN 1 WHEN NOT [t0].[flag] <> 0 THEN 0 ELSE NULL END) AS [any_],
    MIN(CASE WHEN [t0].[flag] <> 0 THEN 1 WHEN NOT [t0].[flag] <> 0 THEN 0 ELSE NULL END) AS [all_],
    SUM(IIF([t0].[flag] <> 0, 1, 0)) AS [nflag]
  FROM [t] AS [t0]
  GROUP BY
    [t0].[grp]
) AS [t1]
