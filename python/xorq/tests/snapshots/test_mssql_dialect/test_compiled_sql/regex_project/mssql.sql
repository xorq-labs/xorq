SELECT
  CASE
    WHEN REGEXP_LIKE([t0].[s], '\d+')
    THEN 1
    WHEN NOT REGEXP_LIKE([t0].[s], '\d+')
    THEN 0
    ELSE NULL
  END AS [found],
  REGEXP_SUBSTR([t0].[s], '(a+)(b*)', 1, 1, 'c', 0) AS [whole],
  REGEXP_SUBSTR([t0].[s], '(a+)(b*)', 1, 1, 'c', 2) AS [group2],
  REGEXP_REPLACE([t0].[s], '(\w)\s+', '\1_') AS [replaced]
FROM [t] AS [t0]
