SELECT
  IIF([t0].[s] IS NULL OR [t0].[grp] IS NULL, NULL, [t0].[s] + [t0].[grp]) AS [cat],
  IIF(5 <= LEN([t0].[s]), [t0].[s], LEFT(REPLICATE('-', 5 - LEN([t0].[s])) + [t0].[s], 5)) AS [lp],
  IIF(5 <= LEN([t0].[s]), [t0].[s], LEFT([t0].[s] + REPLICATE('-', 5 - LEN([t0].[s])), 5)) AS [rp],
  CHARINDEX('x', [t0].[s]) - 1 AS [pos],
  CASE
    WHEN [t0].[s] LIKE '%' + 'z'
    THEN 1
    WHEN NOT [t0].[s] LIKE '%' + 'z'
    THEN 0
    ELSE NULL
  END AS [ends],
  CASE
    WHEN CONTAINS([t0].[s], 'q')
    THEN 1
    WHEN NOT CONTAINS([t0].[s], 'q')
    THEN 0
    ELSE NULL
  END AS [has]
FROM [t] AS [t0]
