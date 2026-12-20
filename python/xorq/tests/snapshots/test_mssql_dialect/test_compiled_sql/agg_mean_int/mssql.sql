SELECT
  [t0].[grp],
  AVG(CAST([t0].[id] AS FLOAT)) AS [mi],
  AVG(IIF([t0].[flag] <> 0, CAST([t0].[i32] AS FLOAT), NULL)) AS [mw],
  AVG(CAST(IIF([t0].[flag] <> 0, 1, 0) AS FLOAT)) AS [mb]
FROM [t] AS [t0]
GROUP BY
  [t0].[grp]
