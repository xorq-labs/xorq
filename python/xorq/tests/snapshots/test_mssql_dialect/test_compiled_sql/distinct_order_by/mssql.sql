SELECT
  [t1].[grp]
FROM (
  SELECT DISTINCT
    [t0].[grp]
  FROM [t] AS [t0]
) AS [t1]
ORDER BY
  CASE WHEN [t1].[grp] IS NULL THEN 1 ELSE 0 END, [t1].[grp] ASC
