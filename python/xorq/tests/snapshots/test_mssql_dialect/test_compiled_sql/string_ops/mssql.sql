SELECT
  LOWER([t0].[s]) AS [lo],
  UPPER([t0].[s]) AS [up],
  (
    LEN('A' + [t0].[s] + 'Z') - 2
  ) AS [n],
  SUBSTRING([t0].[s], IIF((
    1 + 1
  ) >= 1, 1 + 1, 1 + 1 + LEN([t0].[s])), 3) AS [sub],
  SUBSTRING([t0].[s], IIF((
    2 + 1
  ) >= 1, 2 + 1, 2 + 1 + LEN([t0].[s])), LEN([t0].[s])) AS [tail],
  TRIM(' 	
' FROM [t0].[s]) AS [tr],
  TRIM(LEADING ' 	
' FROM [t0].[s]) AS [ltr],
  TRIM(TRAILING ' 	
' FROM [t0].[s]) AS [rtr],
  REPLACE([t0].[s], 'a', 'b') AS [rep],
  REVERSE([t0].[s]) AS [rev],
  REPLICATE([t0].[s], 2) AS [rpt],
  ASCII([t0].[s]) AS [asc]
FROM [t] AS [t0]
