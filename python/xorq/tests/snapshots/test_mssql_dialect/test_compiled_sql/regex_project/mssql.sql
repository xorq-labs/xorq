SELECT
  IIF(REGEXP_LIKE([t0].[s], '\d+'), 1, 0) AS [found],
  REGEXP_SUBSTR([t0].[s], '(a+)(b*)', 1, 1, 'c', 0) AS [whole],
  REGEXP_SUBSTR([t0].[s], '(a+)(b*)', 1, 1, 'c', 2) AS [group2],
  REGEXP_REPLACE([t0].[s], '(\w)\s+', '\1_') AS [replaced]
FROM [t] AS [t0]
