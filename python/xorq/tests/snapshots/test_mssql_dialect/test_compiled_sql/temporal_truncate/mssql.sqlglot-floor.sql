SELECT
  DATETRUNC(month, [t0].[ts]) AS [tm],
  DATETRUNC(year, [t0].[d]) AS [td],
  DATETRUNC(hour, [t0].[ts]) AS [th],
  DATETRUNC(iso_week, [t0].[ts]) AS [tw],
  DATETRUNC(iso_week, [t0].[d]) AS [dw]
FROM [t] AS [t0]
