SELECT
  [t1].[grp],
  IIF([t1].[any_] <> 0, 1, 0) AS [any_],
  IIF([t1].[all_] <> 0, 1, 0) AS [all_],
  [t1].[nflag]
FROM (
  SELECT
    [t0].[grp],
    MAX(IIF([t0].[flag] <> 0, 1, 0)) AS [any_],
    MIN(IIF([t0].[flag] <> 0, 1, 0)) AS [all_],
    SUM(IIF([t0].[flag] <> 0, 1, 0)) AS [nflag]
  FROM [t] AS [t0]
  GROUP BY
    [t0].[grp]
) AS [t1]
