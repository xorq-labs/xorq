SELECT
  CHECKSUM([t0].[s]) AS [h],
  LOWER(CONVERT(VARCHAR(MAX), HASHBYTES('md5', [t0].[s]), 2)) AS [md5],
  LOWER(CONVERT(VARCHAR(MAX), HASHBYTES('sha2_256', [t0].[s]), 2)) AS [sha256],
  HASHBYTES('sha1', [t0].[s]) AS [hb]
FROM [t] AS [t0]
