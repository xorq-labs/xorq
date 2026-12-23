SELECT
  DATEPART(year, [t0].[ts]) AS [y],
  DATEPART(month, [t0].[ts]) AS [mo],
  DATEPART(day, [t0].[ts]) AS [dd],
  DATEPART(hour, [t0].[ts]) AS [h],
  DATEPART(minute, [t0].[ts]) AS [mi],
  DATEPART(second, [t0].[ts]) AS [sec],
  DATEPART(millisecond, [t0].[ts]) AS [ms],
  DATEPART(dayofyear, [t0].[ts]) AS [doy],
  DATEPART(iso_week, [t0].[ts]) AS [wk],
  (
    DATEPART(weekday, [t0].[ts]) + @@DATEFIRST + 5
  ) % 7 AS [dow],
  CASE (
      DATEPART(weekday, [t0].[ts]) + @@DATEFIRST + 5
    ) % 7
    WHEN 0
    THEN 'Monday'
    WHEN 1
    THEN 'Tuesday'
    WHEN 2
    THEN 'Wednesday'
    WHEN 3
    THEN 'Thursday'
    WHEN 4
    THEN 'Friday'
    WHEN 5
    THEN 'Saturday'
    WHEN 6
    THEN 'Sunday'
  END AS [dname],
  DATEDIFF_BIG(second, CAST('1970-01-01 00:00:00' AS DATETIME2), [t0].[ts]) AS [ep],
  CAST(DATEDIFF_BIG(second, CAST('1970-01-01 00:00:00' AS DATETIME2), [t0].[ts]) AS BIGINT) AS [ep64]
FROM [t] AS [t0]
