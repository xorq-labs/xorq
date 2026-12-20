SELECT
  DATETRUNC(MONTH, [t0].[ts]) AS [tm],
  DATETRUNC(YEAR, [t0].[d]) AS [td],
  DATETRUNC(HOUR, [t0].[ts]) AS [th]
FROM [t] AS [t0]
