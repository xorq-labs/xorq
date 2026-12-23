SELECT
  [t1].[grp],
  [t1].[any_],
  [t1].[all_],
  [t1].[nflag]
FROM (
  SELECT
    [t0].[grp],
    MAX(CAST([t0].[flag] AS INTEGER)) AS [any_],
    MIN(CAST([t0].[flag] AS INTEGER)) AS [all_],
    SUM(CAST([t0].[flag] AS BIGINT)) AS [nflag]
  FROM [t] AS [t0]
  GROUP BY
    [t0].[grp]
) AS [t1]
