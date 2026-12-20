SELECT
  DATETRUNC(MONTH, [t0].[ts]) AS [tm],
  DATETRUNC(YEAR, [t0].[d]) AS [td],
  DATETRUNC(HOUR, [t0].[ts]) AS [th],
  DATETRUNC(ISO_WEEK, [t0].[ts]) AS [tw],
  DATETRUNC(ISO_WEEK, [t0].[d]) AS [dw]
FROM [t] AS [t0]
