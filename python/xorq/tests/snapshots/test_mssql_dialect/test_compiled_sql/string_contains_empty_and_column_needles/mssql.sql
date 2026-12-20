SELECT
  CASE
    WHEN DATALENGTH([t0].[s]) >= 0
    THEN 1
    WHEN NOT DATALENGTH([t0].[s]) >= 0
    THEN 0
    ELSE NULL
  END AS [empty],
  CASE
    WHEN (
      CHARINDEX([t0].[grp], [t0].[s]) > 0
      OR (
        DATALENGTH([t0].[grp]) = 0 AND DATALENGTH([t0].[s]) >= 0
      )
    )
    THEN 1
    WHEN NOT (
      CHARINDEX([t0].[grp], [t0].[s]) > 0
      OR (
        DATALENGTH([t0].[grp]) = 0 AND DATALENGTH([t0].[s]) >= 0
      )
    )
    THEN 0
    ELSE NULL
  END AS [column]
FROM [t] AS [t0]
