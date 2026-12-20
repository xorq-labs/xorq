SELECT
  IIF([t0].[s] IS NULL OR [t0].[grp] IS NULL, NULL, CONCAT([t0].[s], [t0].[grp])) AS [cat],
  IIF(
    5 <= LEN([t0].[s]),
    [t0].[s],
    LEFT(CONCAT(REPLICATE('-', 5 - LEN([t0].[s])), [t0].[s]), 5)
  ) AS [lp],
  IIF(
    5 <= LEN([t0].[s]),
    [t0].[s],
    LEFT(CONCAT([t0].[s], REPLICATE('-', 5 - LEN([t0].[s]))), 5)
  ) AS [rp],
  CHARINDEX('x', [t0].[s]) - 1 AS [pos],
  IIF([t0].[s] LIKE CONCAT('%', 'z'), 1, 0) AS [ends],
  IIF(CHARINDEX('q', [t0].[s]) > 0, 1, 0) AS [has]
FROM [t] AS [t0]
