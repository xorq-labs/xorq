SELECT
  DATETRUNC(month, [t0].[ts]) AS [tm],
  DATETRUNC(year, [t0].[d]) AS [td],
  DATETRUNC(hour, [t0].[ts]) AS [th]
FROM [t] AS [t0]
