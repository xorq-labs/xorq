SELECT
  IIF([t0].[x] > 1, 1, 0) AS [gt],
  IIF((
    [t0].[x] > 1
  ) AND [t0].[flag] <> 0, 1, 0) AS [both]
FROM [t] AS [t0]
