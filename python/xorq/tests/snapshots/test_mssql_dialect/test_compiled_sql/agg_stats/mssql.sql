SELECT
  STDEV([t0].[x]) AS [sd],
  STDEVP([t0].[x]) AS [sdp],
  VAR([t0].[x]) AS [var],
  VARP([t0].[x]) AS [varp]
FROM [t] AS [t0]
