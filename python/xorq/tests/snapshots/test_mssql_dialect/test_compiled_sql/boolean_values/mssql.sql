SELECT
  COALESCE([t0].[flag], 0) AS [fn],
  COALESCE(
    [t0].[flag],
    CASE WHEN [t0].[x] > 0 THEN 1 WHEN NOT [t0].[x] > 0 THEN 0 ELSE NULL END
  ) AS [co],
  CASE
    WHEN [t0].[x] > 1
    THEN [t0].[flag]
    ELSE CASE WHEN [t0].[x] < 0 THEN 1 WHEN NOT [t0].[x] < 0 THEN 0 ELSE NULL END
  END AS [cs],
  CAST(NULL AS BIT) AS [nl],
  IIF([t0].[x] > 0, [t0].[flag], 0) AS [ie],
  CASE
    WHEN [t0].[flag] = (
      CASE WHEN [t0].[x] > 0 THEN 1 WHEN NOT [t0].[x] > 0 THEN 0 ELSE NULL END
    )
    THEN 1
    WHEN NOT [t0].[flag] = (
      CASE WHEN [t0].[x] > 0 THEN 1 WHEN NOT [t0].[x] > 0 THEN 0 ELSE NULL END
    )
    THEN 0
    ELSE NULL
  END AS [eq]
FROM [t] AS [t0]
