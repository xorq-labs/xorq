SELECT
  [t4].[id],
  [t4].[i32],
  [t4].[x],
  [t4].[dec],
  [t4].[s],
  [t4].[grp],
  IIF([t4].[flag] <> 0, 1, 0) AS [flag],
  [t4].[d],
  [t4].[ts],
  [t4].[b]
FROM (
  SELECT
    [t2].[id],
    [t2].[i32],
    [t2].[x],
    [t2].[dec],
    [t2].[s],
    [t2].[grp],
    [t2].[flag],
    [t2].[d],
    [t2].[ts],
    [t2].[b]
  FROM [t] AS [t2]
  WHERE
    NOT EXISTS(
      SELECT
        1
      FROM [u] AS [t3]
      WHERE
        [t2].[id] = [t3].[id]
    )
) AS [t4]
