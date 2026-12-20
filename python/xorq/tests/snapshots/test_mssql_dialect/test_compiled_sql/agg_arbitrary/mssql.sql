SELECT
  [t1].[grp],
  [t1].[a],
  [t1].[b],
  [t1].[c]
FROM (
  SELECT
    [t0].[grp],
    MAX([t0].[s]) AS [a],
    MAX(CAST([t0].[flag] AS INTEGER)) AS [b],
    MAX(IIF([t0].[flag] <> 0, [t0].[x], NULL)) AS [c]
  FROM [t] AS [t0]
  GROUP BY
    [t0].[grp]
) AS [t1]
