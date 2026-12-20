SELECT
  CASE WHEN [t0].[x] > 1 THEN 1 WHEN NOT [t0].[x] > 1 THEN 0 ELSE NULL END AS [gt],
  CASE
    WHEN (
      [t0].[x] > 1
    ) AND [t0].[flag] <> 0
    THEN 1
    WHEN NOT (
      (
        [t0].[x] > 1
      ) AND [t0].[flag] <> 0
    )
    THEN 0
    ELSE NULL
  END AS [both]
FROM [t] AS [t0]
