SELECT
  1 AS [i],
  1.5 AS [f],
  'it''s' AS [st],
  CAST('12.34' AS NUMERIC(4, 2)) AS [dc],
  DATEFROMPARTS(2020, 1, 2) AS [dd],
  DATETIME2FROMPARTS(2020, 1, 2, 3, 4, 5, 6, 6) AS [tsl],
  DATETIMEOFFSETFROMPARTS(2020, 1, 2, 3, 4, 5, 0, 0, 0, 6) AS [tsz],
  TIMEFROMPARTS(1, 2, 3, 0, 0) AS [tm],
  CONVERT(VARBINARY, '6162', 2) AS [bn],
  IIF((1 = 1), 1, 0) AS [tf],
  CAST(NULL AS VARCHAR(max)) AS [nl]
FROM [t] AS [t0]
