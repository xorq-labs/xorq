SELECT
  IIF([t0].[s] IS NULL OR [t0].[grp] IS NULL, NULL, CONCAT([t0].[s], [t0].[grp])) AS [cat],
  IIF(
    5 <= (
      LEN(CONCAT('A', [t0].[s], 'Z')) - 2
    ),
    LEFT([t0].[s], 5),
    LEFT(CONCAT(REPLICATE('-', 5 - (
      LEN(CONCAT('A', [t0].[s], 'Z')) - 2
    )), [t0].[s]), 5)
  ) AS [lp],
  IIF(
    5 <= (
      LEN(CONCAT('A', [t0].[s], 'Z')) - 2
    ),
    LEFT([t0].[s], 5),
    LEFT(CONCAT([t0].[s], REPLICATE('-', 5 - (
      LEN(CONCAT('A', [t0].[s], 'Z')) - 2
    ))), 5)
  ) AS [rp],
  CHARINDEX('x', [t0].[s]) - 1 AS [pos],
  CASE
    WHEN [t0].[s] LIKE CONCAT('%', 'z')
    THEN 1
    WHEN NOT [t0].[s] LIKE CONCAT('%', 'z')
    THEN 0
    ELSE NULL
  END AS [ends],
  CASE
    WHEN CHARINDEX('q', [t0].[s]) > 0
    THEN 1
    WHEN NOT CHARINDEX('q', [t0].[s]) > 0
    THEN 0
    ELSE NULL
  END AS [has]
FROM [t] AS [t0]
