# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Details

## [0.6.0] - 2026-12-29
### Details
#### Upgrade notes
- **Breaking:** the `node_hash` of every window node, and of every node above one, changes. A hash copied from an older build's `expr.yaml` or lineage (`--to-unbind-hash`, `serve-unbound`) reports "found no node"; rebuild to get current hashes. Build hashes and cache keys do not change ([#2838](https://github.com/xorq-labs/xorq/pull/2838)).
- Older builds still load, but one that holds a RANGE or one-sided window frame can reload it with the wrong frame, as before. Rebuild those builds ([#2838](https://github.com/xorq-labs/xorq/pull/2838)).
- Builds now record format version 3. xorq 0.5.3 and 0.5.4 refuse them with `BuildFormatVersionError`, so upgrade every reader of a shared catalog before writing to it with 0.6.0 ([#2832](https://github.com/xorq-labs/xorq/pull/2832), [#2838](https://github.com/xorq-labs/xorq/pull/2838)).
- A snapshot cache raises `SessionTableCollisionError` when two live sessions produce one key, even if both hold the same rows. This includes an expression and its own loaded build, or one build loaded twice, in the same process ([#2830](https://github.com/xorq-labs/xorq/pull/2830), [#2842](https://github.com/xorq-labs/xorq/pull/2842)).
- A postgres cache key refuses an unqualified table name that another schema also holds; pass `database=<schema>`. The qualified name has its own key, so that cache starts cold ([#2815](https://github.com/xorq-labs/xorq/pull/2815)).
- `xorq catalog replay --rebuild` keeps the ops that `--code` produced instead of evaluating the code again ([#2839](https://github.com/xorq-labs/xorq/pull/2839)).
- A run's `meta.json` records `status` `error` on any raise, including Ctrl-C or an exception with no message, where 0.5.4 recorded `ok` ([#2869](https://github.com/xorq-labs/xorq/pull/2869)).

#### Changed
- Authenticate GCP jobs with workload identity federation by @dlovell in [#2829](https://github.com/xorq-labs/xorq/pull/2829)
- Rewrite What is Xorq? around the five-payment story by @hussainsultan in [#2834](https://github.com/xorq-labs/xorq/pull/2834)
- Expr.yaml stores each pickle once by @hussainsultan in [#2832](https://github.com/xorq-labs/xorq/pull/2832)
- Record the cache key and catalog in a run's meta.json by @hussainsultan in [#2843](https://github.com/xorq-labs/xorq/pull/2843)

#### Fixed
- Fix CSS issues found in a full-site sweep by @hussainsultan in [#2825](https://github.com/xorq-labs/xorq/pull/2825)
- Fix broken reference links and fragments by @hussainsultan in [#2814](https://github.com/xorq-labs/xorq/pull/2814)
- Redact credentials from source locations in error messages by @hussainsultan in [#2805](https://github.com/xorq-labs/xorq/pull/2805)
- Load a join of one relation to itself by @hussainsultan in [#2827](https://github.com/xorq-labs/xorq/pull/2827)
- Qualify the cache-key table lookup with its schema by @hussainsultan in [#2815](https://github.com/xorq-labs/xorq/pull/2815)
- Two RemoteTables of one remote expression load apart by @hussainsultan in [#2831](https://github.com/xorq-labs/xorq/pull/2831)
- Run pin, unpin and rebase in the entry's environment by @hussainsultan in [#2816](https://github.com/xorq-labs/xorq/pull/2816)
- Bundle in-memory sqlite tables into builds by @dlovell in [#2836](https://github.com/xorq-labs/xorq/pull/2836)
- A snapshot key refuses two sessions' same-named tables in one expression by @hussainsultan in [#2830](https://github.com/xorq-labs/xorq/pull/2830)
- Refuse a snapshot key two live sessions produce in one process by @dlovell in [#2842](https://github.com/xorq-labs/xorq/pull/2842)
- Key an in-memory sqlite table by name, under both snapshot refusals by @dlovell in [#2837](https://github.com/xorq-labs/xorq/pull/2837)
- Run expr UDFs trained on equal scalar expressions by @hussainsultan in [#2840](https://github.com/xorq-labs/xorq/pull/2840)
- Run a shared training expression once per execution by @hussainsultan in [#2841](https://github.com/xorq-labs/xorq/pull/2841)
- Replay --rebuild keeps the ops an entry stored by @hussainsultan in [#2839](https://github.com/xorq-labs/xorq/pull/2839)
- **Breaking:** Keep window frame kind and typed bounds in expr.yaml by @hussainsultan in [#2838](https://github.com/xorq-labs/xorq/pull/2838)
- Child-only cache fields, entry_hashes as a list, no cache node on a failed run by @dlovell in [#2869](https://github.com/xorq-labs/xorq/pull/2869)

## [0.5.4] - 2026-12-19
### Details
#### Added
- Add "Share a ledger" continuing the payments quickstart by @hussainsultan in [#2820](https://github.com/xorq-labs/xorq/pull/2820)

#### Changed
- Share connections across Catalog.load with con_cache by @hussainsultan in [#2800](https://github.com/xorq-labs/xorq/pull/2800)
- Walk each subtree once per decomposition by @hussainsultan in [#2808](https://github.com/xorq-labs/xorq/pull/2808)
- One connection per connection content via an opt-in SessionPool by @hussainsultan in [#2806](https://github.com/xorq-labs/xorq/pull/2806)
- Lead with a runnable five-payment walkthrough by @hussainsultan in [#2795](https://github.com/xorq-labs/xorq/pull/2795)
- Say the build hash covers the pipeline, not its environment by @hussainsultan in [#2811](https://github.com/xorq-labs/xorq/pull/2811)
- Organize navigation around what developers want to do by @hussainsultan in [#2812](https://github.com/xorq-labs/xorq/pull/2812)
- Say where the docs mean a ledger when they say catalog by @hussainsultan in [#2813](https://github.com/xorq-labs/xorq/pull/2813)
- Make "Your first build" run on a clean install; payments example for Claude Code by @hussainsultan in [#2817](https://github.com/xorq-labs/xorq/pull/2817)
- Examples extra on onboarding pages; lead What's Xorq? with work saved by @hussainsultan in [#2821](https://github.com/xorq-labs/xorq/pull/2821)
- Footer Quickstart points at the five-minute quickstart by @hussainsultan in [#2819](https://github.com/xorq-labs/xorq/pull/2819)
- Sync plugin page with the current Claude Code plugin by @hussainsultan in [#2818](https://github.com/xorq-labs/xorq/pull/2818)
- Document all twelve backends, including Databricks by @hussainsultan in [#2824](https://github.com/xorq-labs/xorq/pull/2824)
- Extract a build's lineage from its expr.yaml translation by @hussainsultan in [#2797](https://github.com/xorq-labs/xorq/pull/2797)

#### Fixed
- Cancel an exchange whose input fails instead of hanging by @hussainsultan in [#2793](https://github.com/xorq-labs/xorq/pull/2793)
- Clone a backend for a profile without reconnecting by @hussainsultan in [#2802](https://github.com/xorq-labs/xorq/pull/2802)
- Don't fuse or pick a backend across two databases by @hussainsultan in [#2804](https://github.com/xorq-labs/xorq/pull/2804)
- Raise when registered leaves share a name but not content by @hussainsultan in [#2803](https://github.com/xorq-labs/xorq/pull/2803)
- Don't share an in-memory duckdb connection through con_cache by @hussainsultan in [#2807](https://github.com/xorq-labs/xorq/pull/2807)
- Fix the install check, penguins quickstart and reference links by @hussainsultan in [#2810](https://github.com/xorq-labs/xorq/pull/2810)
- A pooled single-entry catalog run re-invokes when its pinned xorq has the pool by @hussainsultan in [#2809](https://github.com/xorq-labs/xorq/pull/2809)
- Stack the footer above the sticky sidebars by @hussainsultan in [#2823](https://github.com/xorq-labs/xorq/pull/2823)

## [0.5.3] - 2026-12-16
### Details
#### Changed
- Record an integer build format version and refuse newer ones by @dlovell in [#2778](https://github.com/xorq-labs/xorq/pull/2778)
- Style-check Python written through Bash by @dlovell in [#2787](https://github.com/xorq-labs/xorq/pull/2787)
- Stop an entry's lineage and SQL at its catalog sources by @hussainsultan in [#2790](https://github.com/xorq-labs/xorq/pull/2790)
- Join an entry's lineage to its upstreams with --upstreams by @hussainsultan in [#2791](https://github.com/xorq-labs/xorq/pull/2791)
- Open a catalog source's upstream lineage with `u` by @hussainsultan in [#2792](https://github.com/xorq-labs/xorq/pull/2792)
- Move the docs onto xorq.dev's light retheme by @hussainsultan in [#2794](https://github.com/xorq-labs/xorq/pull/2794)

#### Fixed
- Run-unbound accepts the hash serve-unbound accepts by @dlovell in [#2773](https://github.com/xorq-labs/xorq/pull/2773)
- Build literals holding nested temporals or binary values by @dlovell in [#2774](https://github.com/xorq-labs/xorq/pull/2774)
- Pin a golden node_token per op type by @dlovell in [#2779](https://github.com/xorq-labs/xorq/pull/2779)
- Return an empty array for a zero integer range step by @mesejo in [#2784](https://github.com/xorq-labs/xorq/pull/2784)
- Reject unknown insert modes instead of appending by @mesejo in [#2785](https://github.com/xorq-labs/xorq/pull/2785)
- Raise TypeError for non-table data in insert and upsert by @mesejo in [#2783](https://github.com/xorq-labs/xorq/pull/2783)
- Deferred reads record dict and list reader kwargs by @mesejo in [#2470](https://github.com/xorq-labs/xorq/pull/2470)
- Stop reading an exchange's input once the call has ended by @mesejo in [#2517](https://github.com/xorq-labs/xorq/pull/2517)
- Write keypair env files in a form direnv can load by @dlovell in [#2786](https://github.com/xorq-labs/xorq/pull/2786)
- Refuse two sessions' same-named tables on one ref by @dlovell in [#2782](https://github.com/xorq-labs/xorq/pull/2782)
- List each backend once in the sidecar by @hussainsultan in [#2788](https://github.com/xorq-labs/xorq/pull/2788)
- A composed-entry fixture and a sidecar size probe by @hussainsultan in [#2789](https://github.com/xorq-labs/xorq/pull/2789)

## [0.5.2] - 2026-12-03
### Details
#### Changed
- Reach fonts and the wordmark relative to the stylesheet by @hussainsultan in [#2744](https://github.com/xorq-labs/xorq/pull/2744)
- Serve the docs at xorq.dev/opensource by @hussainsultan in [#2745](https://github.com/xorq-labs/xorq/pull/2745)
- Move to xorq-datafusion 0.4.0 native TeeTableProvider by @mesejo in [#2765](https://github.com/xorq-labs/xorq/pull/2765)
- Compile asof joins to DataFusion's native ASOF JOIN by @mesejo in [#2767](https://github.com/xorq-labs/xorq/pull/2767)
- Compile argmax and argmin via ordered first_value by @mesejo in [#2768](https://github.com/xorq-labs/xorq/pull/2768)
- Compile RowID as a zero-based row number by @mesejo in [#2769](https://github.com/xorq-labs/xorq/pull/2769)
- Compile TimestampRange to DataFusion range() by @mesejo in [#2770](https://github.com/xorq-labs/xorq/pull/2770)
- Compile ArrayZip to DataFusion arrays_zip by @mesejo in [#2772](https://github.com/xorq-labs/xorq/pull/2772)
- Compile multi-quantiles as make_array of percentiles by @mesejo in [#2775](https://github.com/xorq-labs/xorq/pull/2775)
- Document tz-aware calendar steps in range by @mesejo in [#2776](https://github.com/xorq-labs/xorq/pull/2776)

#### Fixed
- Quote database and catalog names in DDL by @mesejo in [#2723](https://github.com/xorq-labs/xorq/pull/2723)
- Name the command when an exchange is unknown by @mesejo in [#2722](https://github.com/xorq-labs/xorq/pull/2722)
- Cast to int8 and unsigned ints via arrow_cast by @mesejo in [#2725](https://github.com/xorq-labs/xorq/pull/2725)
- Pin create_table from a zero-row DataFrame by @mesejo in [#2726](https://github.com/xorq-labs/xorq/pull/2726)
- Raise TypeError for geography instead of asserting by @mesejo in [#2730](https://github.com/xorq-labs/xorq/pull/2730)
- Keep nulls in month delta by @mesejo in [#2729](https://github.com/xorq-labs/xorq/pull/2729)
- Drop duplicate self in FlightClient.upload by @mesejo in [#2728](https://github.com/xorq-labs/xorq/pull/2728)
- Pass table name to pragma_table_info as a string literal by @mesejo in [#2727](https://github.com/xorq-labs/xorq/pull/2727)
- List tables of the given database in list_tables by @mesejo in [#2731](https://github.com/xorq-labs/xorq/pull/2731)
- Pin create_table into a second database by @mesejo in [#2732](https://github.com/xorq-labs/xorq/pull/2732)
- Read the insert target's schema from its database by @mesejo in [#2733](https://github.com/xorq-labs/xorq/pull/2733)
- Resolve the session's default catalog and schema by @mesejo in [#2734](https://github.com/xorq-labs/xorq/pull/2734)
- Cover default-catalog drop and runtime SET by @mesejo in [#2735](https://github.com/xorq-labs/xorq/pull/2735)
- Arrow_cast nested and try casts to int8/unsigned by @mesejo in [#2736](https://github.com/xorq-labs/xorq/pull/2736)
- Raise on unknown command in get_exchange by @mesejo in [#2737](https://github.com/xorq-labs/xorq/pull/2737)
- Arrow_cast uuid, json, inet and macaddr leaves as Utf8 by @mesejo in [#2738](https://github.com/xorq-labs/xorq/pull/2738)
- Name the view on a qualified insert by @mesejo in [#2739](https://github.com/xorq-labs/xorq/pull/2739)
- Arrow_try_cast to large string, decimal, timestamp by @mesejo in [#2740](https://github.com/xorq-labs/xorq/pull/2740)
- Cast to struct, map, uuid, json, inet; emit TRY_CAST by @mesejo in [#2741](https://github.com/xorq-labs/xorq/pull/2741)
- Make insert overwrite=True replace rows by @mesejo in [#2742](https://github.com/xorq-labs/xorq/pull/2742)
- Abort upload_batches when the reader raises by @mesejo in [#2743](https://github.com/xorq-labs/xorq/pull/2743)
- Compile DateDelta to the date_delta UDF by @mesejo in [#2747](https://github.com/xorq-labs/xorq/pull/2747)
- Refuse distinct exchangers sharing a command by @mesejo in [#2748](https://github.com/xorq-labs/xorq/pull/2748)
- Return the table written to database= from create_table and upsert by @mesejo in [#2746](https://github.com/xorq-labs/xorq/pull/2746)
- Raise ValueError from create_table without obj or schema by @mesejo in [#2749](https://github.com/xorq-labs/xorq/pull/2749)
- Compile date literals to Date32 by @mesejo in [#2751](https://github.com/xorq-labs/xorq/pull/2751)
- Unpack a (catalog, database) tuple in table() by @mesejo in [#2750](https://github.com/xorq-labs/xorq/pull/2750)
- Count whole weeks in week delta like duckdb by @mesejo in [#2752](https://github.com/xorq-labs/xorq/pull/2752)
- Keep the table when create_table(overwrite=True) fails by @mesejo in [#2753](https://github.com/xorq-labs/xorq/pull/2753)
- Cast create_table obj to the given schema by @mesejo in [#2754](https://github.com/xorq-labs/xorq/pull/2754)
- Compute epoch_seconds on dates from day counts by @mesejo in [#2755](https://github.com/xorq-labs/xorq/pull/2755)
- Raise on create_table(temp=True) by @mesejo in [#2756](https://github.com/xorq-labs/xorq/pull/2756)
- Drop the pandas index when writing a DataFrame by @mesejo in [#2757](https://github.com/xorq-labs/xorq/pull/2757)
- Execute a foreign expr on its own backend in writes by @mesejo in [#2758](https://github.com/xorq-labs/xorq/pull/2758)
- Overwrite create_table in place in one commit by @mesejo in [#2759](https://github.com/xorq-labs/xorq/pull/2759)
- Hash value nodes children-first without recursion by @mesejo in [#2762](https://github.com/xorq-labs/xorq/pull/2762)
- Pin NULL integer to interval yields NULL by @mesejo in [#2760](https://github.com/xorq-labs/xorq/pull/2760)
- Write train_test_splits unique_key in column order by @dlovell in [#2766](https://github.com/xorq-labs/xorq/pull/2766)
- Pin Sample as a random() filter, not TABLESAMPLE by @mesejo in [#2771](https://github.com/xorq-labs/xorq/pull/2771)
- Name nodes by their serialized form, not a SQL compile by @mesejo in [#2399](https://github.com/xorq-labs/xorq/pull/2399)
- Bracket bitwise NOT so arithmetic on it is correct by @mesejo in [#2777](https://github.com/xorq-labs/xorq/pull/2777)
- Bracket day-of-week index so arithmetic on it is correct by @mesejo in [#2780](https://github.com/xorq-labs/xorq/pull/2780)

## [0.5.1] - 2026-11-24
### Details
#### Changed
- Expose Profile and Profiles as xorq.profiles and on xorq.api by @mesejo in [#2684](https://github.com/xorq-labs/xorq/pull/2684)
- Drop the no-op uncommitted-changes guard by @mesejo in [#2701](https://github.com/xorq-labs/xorq/pull/2701)
- Tokenize attrs classes without __dasher_tokenize__ by their fields by @mesejo in [#2704](https://github.com/xorq-labs/xorq/pull/2704)
- Stop re-running bare_install and scripts/ tests in the core runs by @mesejo in [#2707](https://github.com/xorq-labs/xorq/pull/2707)
- Build without importing sklearn by @mesejo in [#2708](https://github.com/xorq-labs/xorq/pull/2708)
- Cut the annex job's wall time by @mesejo in [#2706](https://github.com/xorq-labs/xorq/pull/2706)
- Key deferred local reads on content md5 by default by @mesejo in [#2716](https://github.com/xorq-labs/xorq/pull/2716)

#### Fixed
- Run each exchange task on its own thread by @mesejo in [#2687](https://github.com/xorq-labs/xorq/pull/2687)
- Flight_serve names the tables unless exactly one unbinds by @mesejo in [#2685](https://github.com/xorq-labs/xorq/pull/2685)
- Write catalog state files atomically by @mesejo in [#2686](https://github.com/xorq-labs/xorq/pull/2686)
- Map large_string and binary_view columns to SQL types by @mesejo in [#2541](https://github.com/xorq-labs/xorq/pull/2541)
- Keep LargeString when inferring a parquet schema by @mesejo in [#2507](https://github.com/xorq-labs/xorq/pull/2507)
- Create schema-only tables with LargeString columns by @mesejo in [#2697](https://github.com/xorq-labs/xorq/pull/2697)
- Keep an entry's mtime when staging and getting it by @mesejo in [#2690](https://github.com/xorq-labs/xorq/pull/2690)
- Stream on a cursor when every relation is allow-listed by @mesejo in [#2699](https://github.com/xorq-labs/xorq/pull/2699)
- Create_table honours database= by @mesejo in [#2702](https://github.com/xorq-labs/xorq/pull/2702)
- Bound the concurrent-writers test's process wait by @mesejo in [#2705](https://github.com/xorq-labs/xorq/pull/2705)
- Give loaded sklearn estimators their list params back by @mesejo in [#2709](https://github.com/xorq-labs/xorq/pull/2709)
- Build nested sklearn estimators with numpy params by @mesejo in [#2710](https://github.com/xorq-labs/xorq/pull/2710)
- Stream LargeString columns at their declared width by @mesejo in [#2698](https://github.com/xorq-labs/xorq/pull/2698)
- Replay --rebuild keeps rebased_from by @mesejo in [#2692](https://github.com/xorq-labs/xorq/pull/2692)
- Key udxf command on its schemas by @mesejo in [#2711](https://github.com/xorq-labs/xorq/pull/2711)
- Hash the training expr in Pipeline.fit by @mesejo in [#2712](https://github.com/xorq-labs/xorq/pull/2712)
- Stamp cache keys from the table's own database by @mesejo in [#2713](https://github.com/xorq-labs/xorq/pull/2713)
- Build test_complex tables in-test, not from R2 by @mesejo in [#2717](https://github.com/xorq-labs/xorq/pull/2717)
- Tokenize numpy array-function dispatchers by @mesejo in [#2714](https://github.com/xorq-labs/xorq/pull/2714)
- Key post_process_fn and udwf function in cache key by @mesejo in [#2715](https://github.com/xorq-labs/xorq/pull/2715)

#### Removed
- Remove a python UDF by its function name before re-registering by @mesejo in [#2703](https://github.com/xorq-labs/xorq/pull/2703)

## [0.5.0] - 2026-11-17
### Details
#### Changed
- Cancel superseded pull request runs by @mesejo in [#2632](https://github.com/xorq-labs/xorq/pull/2632)
- Start only postgres, from the cached build, in examples and ibis-compat by @mesejo in [#2633](https://github.com/xorq-labs/xorq/pull/2633)
- Keep Hacker News items between examples runs by @mesejo in [#2634](https://github.com/xorq-labs/xorq/pull/2634)
- Run benchmarks only on push to main by @mesejo in [#2635](https://github.com/xorq-labs/xorq/pull/2635)
- Drop the apt step that installs nothing the tests use by @mesejo in [#2640](https://github.com/xorq-labs/xorq/pull/2640)
- Run the examples job under xdist by @mesejo in [#2639](https://github.com/xorq-labs/xorq/pull/2639)
- Cache the ibis testing data between runs by @mesejo in [#2642](https://github.com/xorq-labs/xorq/pull/2642)
- Run lowest-direct on the floor Python only for pull requests by @mesejo in [#2643](https://github.com/xorq-labs/xorq/pull/2643)
- Stop starting postgres in the ibis compatibility jobs by @mesejo in [#2647](https://github.com/xorq-labs/xorq/pull/2647)
- Start the test postgres from one composite action by @mesejo in [#2648](https://github.com/xorq-labs/xorq/pull/2648)
- Restore test coverage the throughput changes dropped by @mesejo in [#2649](https://github.com/xorq-labs/xorq/pull/2649)
- Select floor-sensitive flight tests by a dep_floor marker by @mesejo in [#2651](https://github.com/xorq-labs/xorq/pull/2651)
- Resolve only declared backend names on xorq.api by @mesejo in [#2654](https://github.com/xorq-labs/xorq/pull/2654)
- Run the flight tests in their own xorq_flight job by @mesejo in [#2652](https://github.com/xorq-labs/xorq/pull/2652)
- Measure coverage with sys.monitoring by @mesejo in [#2658](https://github.com/xorq-labs/xorq/pull/2658)
- Tee RemoteTable streams on datafusion with batchcorder-datafusion by @mesejo in [#2660](https://github.com/xorq-labs/xorq/pull/2660)
- Stop presenting devcontainer as contributor setup by @dlovell in [#2668](https://github.com/xorq-labs/xorq/pull/2668)
- Sync fragments with xorq-labs/xorq-envrcs by @dlovell in [#2670](https://github.com/xorq-labs/xorq/pull/2670)
- Document the ls accessor by @mesejo in [#2688](https://github.com/xorq-labs/xorq/pull/2688)
- Bump batchcorder to 0.1.4 by @mesejo in [#2695](https://github.com/xorq-labs/xorq/pull/2695)

#### Fixed
- Run the cached-fetcher template end to end once per push by @mesejo in [#2636](https://github.com/xorq-labs/xorq/pull/2636)
- Run TUI tests on one storage backend by @mesejo in [#2637](https://github.com/xorq-labs/xorq/pull/2637)
- Point example postgres connections at the job's own postgres by @mesejo in [#2638](https://github.com/xorq-labs/xorq/pull/2638)
- Run the uv end-to-end catalog tests on git only by @mesejo in [#2641](https://github.com/xorq-labs/xorq/pull/2641)
- Run storage-invariant catalog CLI tests on git only by @mesejo in [#2644](https://github.com/xorq-labs/xorq/pull/2644)
- Run the build-and-run tests in-process by @mesejo in [#2645](https://github.com/xorq-labs/xorq/pull/2645)
- Install git-annex from the annex extra in the catalog job by @mesejo in [#2646](https://github.com/xorq-labs/xorq/pull/2646)
- Run ibis_utils tests in core by declaring ibis's duckdb extra by @mesejo in [#2650](https://github.com/xorq-labs/xorq/pull/2650)
- Refuse a repeated -a and warn on a conflicting consumed --rename by @mesejo in [#2655](https://github.com/xorq-labs/xorq/pull/2655)
- Drive the unfinished exchange from one thread by @mesejo in [#2653](https://github.com/xorq-labs/xorq/pull/2653)
- Refuse a repeated -a on compose, join and union by @mesejo in [#2656](https://github.com/xorq-labs/xorq/pull/2656)
- Say where rebase --profile looks for a stored profile by @mesejo in [#2657](https://github.com/xorq-labs/xorq/pull/2657)
- Read a query's schema from its plan, not a temporary view by @mesejo in [#2661](https://github.com/xorq-labs/xorq/pull/2661)
- Render a qualified table location in the backend's dialect by @mesejo in [#2662](https://github.com/xorq-labs/xorq/pull/2662)
- Keep Table.sql's own WITH RECURSIVE ahead of the hoisted CTEs by @mesejo in [#2664](https://github.com/xorq-labs/xorq/pull/2664)
- Register memtables before Table.sql probes the query schema by @mesejo in [#2665](https://github.com/xorq-labs/xorq/pull/2665)
- Keep CTE options when Table.sql hoists a query's CTEs by @mesejo in [#2666](https://github.com/xorq-labs/xorq/pull/2666)
- Follow only string node_refs, and none inside literal data by @mayuriphad in [#2667](https://github.com/xorq-labs/xorq/pull/2667)
- A fitted model's key carries its training relations by @dlovell in [#2671](https://github.com/xorq-labs/xorq/pull/2671)
- Accept temp=True in create_table by @mesejo in [#2679](https://github.com/xorq-labs/xorq/pull/2679)
- Read csv through the default backend by @mesejo in [#2680](https://github.com/xorq-labs/xorq/pull/2680)
- Read_record_batches returns the table it ingested into by @mesejo in [#2681](https://github.com/xorq-labs/xorq/pull/2681)
- Ingest record batches through a staged parquet file by @mesejo in [#2682](https://github.com/xorq-labs/xorq/pull/2682)
- Leave sources on separate connections unfused by @mesejo in [#2683](https://github.com/xorq-labs/xorq/pull/2683)
- Keep a scalar UDF's config through build and load by @mesejo in [#2678](https://github.com/xorq-labs/xorq/pull/2678)
- Cast narrow-integer UDF arguments to their declared type by @mesejo in [#2689](https://github.com/xorq-labs/xorq/pull/2689)
- Rebuild asof join links through asof_join by @mesejo in [#2694](https://github.com/xorq-labs/xorq/pull/2694)

## [0.4.12] - 2026-11-11
### Details
#### Changed
- Stream uploads into ADBC-ingesting backends by @mesejo in [#2568](https://github.com/xorq-labs/xorq/pull/2568)
- Give check-sources --json leaves a node_ref, profile and paths by @mesejo in [#2571](https://github.com/xorq-labs/xorq/pull/2571)
- Cache just and the gizmosql server binary instead of downloading them by @mesejo in [#2573](https://github.com/xorq-labs/xorq/pull/2573)
- Name each entry on stderr while check-sources --json sweeps by @mesejo in [#2572](https://github.com/xorq-labs/xorq/pull/2572)
- Record the check-sources and rebase design by @mesejo in [#2598](https://github.com/xorq-labs/xorq/pull/2598)
- Check-sources help no longer says pinned bytes are archived by @mesejo in [#2599](https://github.com/xorq-labs/xorq/pull/2599)
- Rebase --swap re-points a table source by @mesejo in [#2610](https://github.com/xorq-labs/xorq/pull/2610)
- Refuse a swap beside an unswapped source that drifted by @mesejo in [#2613](https://github.com/xorq-labs/xorq/pull/2613)
- Rebase --swap re-points an external read to a new path by @mesejo in [#2616](https://github.com/xorq-labs/xorq/pull/2616)
- Let --rename combine with --swap, by the old name by @mesejo in [#2615](https://github.com/xorq-labs/xorq/pull/2615)
- Record each --swap in the rebased entry by @mesejo in [#2619](https://github.com/xorq-labs/xorq/pull/2619)
- Rebase --swap carries a new file into a bundled read by @mesejo in [#2617](https://github.com/xorq-labs/xorq/pull/2617)
- Move swapped sources to a stored --profile connection by @mesejo in [#2620](https://github.com/xorq-labs/xorq/pull/2620)
- Compile a rebased entry per backend before cataloging it by @mesejo in [#2622](https://github.com/xorq-labs/xorq/pull/2622)

#### Fixed
- Accept a list of paths in deferred_read_parquet/csv by @mesejo in [#2369](https://github.com/xorq-labs/xorq/pull/2369)
- Pin that an ingesting backend's type mapping is not drift by @mesejo in [#2574](https://github.com/xorq-labs/xorq/pull/2574)
- Check-sources footer counts a table-missing entry as drifted by @mayuriphad in [#2466](https://github.com/xorq-labs/xorq/pull/2466)
- Count check-sources footer entries by their rolled-up state by @mesejo in [#2597](https://github.com/xorq-labs/xorq/pull/2597)
- Serialize an expression in one post-order pass by @mesejo in [#2397](https://github.com/xorq-labs/xorq/pull/2397)
- Load_expr no longer recurses once per node by @mesejo in [#2350](https://github.com/xorq-labs/xorq/pull/2350)
- Check-sources counts a relocated pin as pinned by @mesejo in [#2600](https://github.com/xorq-labs/xorq/pull/2600)
- Cache key works on tables without an id column by @mesejo in [#2601](https://github.com/xorq-labs/xorq/pull/2601)
- Cache key works on views and WITHOUT ROWID tables by @mesejo in [#2602](https://github.com/xorq-labs/xorq/pull/2602)
- Compile strftime, string parsing, as_interval and bucket by @mesejo in [#2603](https://github.com/xorq-labs/xorq/pull/2603)
- Group by a key that shadows a column without hiding it by @mesejo in [#2608](https://github.com/xorq-labs/xorq/pull/2608)
- A rebase refused once its hash is derived reports it by @mesejo in [#2605](https://github.com/xorq-labs/xorq/pull/2605)
- Give each catalog test its own content cache by @mesejo in [#2606](https://github.com/xorq-labs/xorq/pull/2606)
- A synced rebase, pin or unpin that stops says what is left to push by @mesejo in [#2607](https://github.com/xorq-labs/xorq/pull/2607)
- Refuse a swap under a SQL view by @mesejo in [#2611](https://github.com/xorq-labs/xorq/pull/2611)
- Pin that a rebase copies a bundled read from the old archive by @mesejo in [#2612](https://github.com/xorq-labs/xorq/pull/2612)
- Rebase --swap --json prints its document by @mesejo in [#2614](https://github.com/xorq-labs/xorq/pull/2614)
- Pin that a swap re-points a namespaced table by @mesejo in [#2618](https://github.com/xorq-labs/xorq/pull/2618)
- Open a --profile destination without creating its sqlite database by @mesejo in [#2621](https://github.com/xorq-labs/xorq/pull/2621)
- Key a bundled read apart from an external read at its member path by @mesejo in [#2623](https://github.com/xorq-labs/xorq/pull/2623)
- Refuse a --profile move that only re-points a read's connection by @mesejo in [#2624](https://github.com/xorq-labs/xorq/pull/2624)
- Build the bundled-read keying entry on one connection by @mesejo in [#2628](https://github.com/xorq-labs/xorq/pull/2628)
- Pin that a swap re-points every binding sharing one key by @mesejo in [#2627](https://github.com/xorq-labs/xorq/pull/2627)
- Compile a UDF's computed argument in the rebase compile check by @mesejo in [#2625](https://github.com/xorq-labs/xorq/pull/2625)
- Allow a --profile move beside a payload that runs on its own by @mesejo in [#2626](https://github.com/xorq-labs/xorq/pull/2626)
- Close the --profile connection when a rebase returns by @mesejo in [#2630](https://github.com/xorq-labs/xorq/pull/2630)
- Move every source off a gone database with --profile by @mesejo in [#2629](https://github.com/xorq-labs/xorq/pull/2629)

#### Removed
- Delete four tests that duplicate another test verbatim by @mesejo in [#2569](https://github.com/xorq-labs/xorq/pull/2569)

## New Contributors
* @mayuriphad made their first contribution in [#2466](https://github.com/xorq-labs/xorq/pull/2466)
## [0.4.11] - 2026-11-03
### Details
#### Added
- Add xorq catalog rebase --json by @mesejo in [#2356](https://github.com/xorq-labs/xorq/pull/2356)

#### Changed
- Drop the Ibis mentions by @mesejo in [#2549](https://github.com/xorq-labs/xorq/pull/2549)
- Describe Xorq as an IR, a ledger and a CLI by @mesejo in [#2552](https://github.com/xorq-labs/xorq/pull/2552)
- Rebase --dry-run, --no-add, and rebased_from provenance by @mesejo in [#2354](https://github.com/xorq-labs/xorq/pull/2354)
- Rebase reports every outcome explicitly by @mesejo in [#2358](https://github.com/xorq-labs/xorq/pull/2358)
- Refresh_schemas follows a renamed column under a mark by @mesejo in [#2554](https://github.com/xorq-labs/xorq/pull/2554)
- Rebase --rename for a source bound once by @mesejo in [#2359](https://github.com/xorq-labs/xorq/pull/2359)
- Report rebase renames in --json by @mesejo in [#2555](https://github.com/xorq-labs/xorq/pull/2555)
- Rebase --rename across a source's bindings by @mesejo in [#2556](https://github.com/xorq-labs/xorq/pull/2556)
- Gate formatting on the merge path by @mesejo in [#2280](https://github.com/xorq-labs/xorq/pull/2280)
- Record that cache storage is not build identity by @mesejo in [#2511](https://github.com/xorq-labs/xorq/pull/2511)

#### Fixed
- Never match a null join key with a null key by @mesejo in [#2544](https://github.com/xorq-labs/xorq/pull/2544)
- Rebase reports a failed push as its own outcome, exit 5 by @mesejo in [#2551](https://github.com/xorq-labs/xorq/pull/2551)
- Name the hash or tag when no node matches by @mesejo in [#2524](https://github.com/xorq-labs/xorq/pull/2524)
- Run the self-join properties on pandas and sqlite by @mesejo in [#2565](https://github.com/xorq-labs/xorq/pull/2565)
- EntryReport reports an unreadable record instead of raising by @theluckystrike in [#2553](https://github.com/xorq-labs/xorq/pull/2553)
- EntryReport covers every probed leaf, one verdict rule by @mesejo in [#2566](https://github.com/xorq-labs/xorq/pull/2566)
- Deferred_read_csv infers the schema with the reader kwargs by @mesejo in [#2478](https://github.com/xorq-labs/xorq/pull/2478)
- Fold every read kwarg but path, location and name into Read identity by @mesejo in [#2480](https://github.com/xorq-labs/xorq/pull/2480)
- Let ctx.exit and Abort through the CLI error handlers by @mesejo in [#2526](https://github.com/xorq-labs/xorq/pull/2526)
- Key and write a same-cache stack once, as its innermost node by @mesejo in [#2386](https://github.com/xorq-labs/xorq/pull/2386)
- Pin key agreement across every CachedNode keying site by @mesejo in [#2385](https://github.com/xorq-labs/xorq/pull/2385)

## New Contributors
* @theluckystrike made their first contribution in [#2553](https://github.com/xorq-labs/xorq/pull/2553)
## [0.4.10] - 2026-10-27
### Details
#### Added
- Add ShutdownAction so a served process can be stopped remotely by @mesejo in [#2506](https://github.com/xorq-labs/xorq/pull/2506)
- Add reads accessor listing Read nodes by @mesejo in [#2508](https://github.com/xorq-labs/xorq/pull/2508)
- Add read_record_batches to the datafusion backend by @mesejo in [#2514](https://github.com/xorq-labs/xorq/pull/2514)
- Add Hypothesis and a pandas-vs-duckdb numeric property by @mesejo in [#2520](https://github.com/xorq-labs/xorq/pull/2520)

#### Changed
- Explicit write mode for uploads by @mesejo in [#2515](https://github.com/xorq-labs/xorq/pull/2515)
- Open with the IR, ledger and CLI, and refresh the walkthrough by @hussainsultan in [#2502](https://github.com/xorq-labs/xorq/pull/2502)
- Rebase moves no alias unless asked; pin/unpin refuse -a on another entry by @mesejo in [#2348](https://github.com/xorq-labs/xorq/pull/2348)
- Merge the duplicate table translate arms by @mesejo in [#2522](https://github.com/xorq-labs/xorq/pull/2522)
- Document the review gate, draft publish and PyPI check

#### Fixed
- Accept non-identifier column names in pandas UDF schemas by @mesejo in [#2494](https://github.com/xorq-labs/xorq/pull/2494)
- Keep column order in schema and struct registry refs by @mesejo in [#2495](https://github.com/xorq-labs/xorq/pull/2495)
- Render zero-arg window functions and xorq relations by @mesejo in [#2503](https://github.com/xorq-labs/xorq/pull/2503)
- Round-trip window functions and stop crashing on FlightExpr by @mesejo in [#2504](https://github.com/xorq-labs/xorq/pull/2504)
- Compile exact Quantile on the datafusion backend by @mesejo in [#2505](https://github.com/xorq-labs/xorq/pull/2505)
- Order make_udxf output by the declared schema out by @mesejo in [#2509](https://github.com/xorq-labs/xorq/pull/2509)
- Name the view when inserting into one by @mesejo in [#2510](https://github.com/xorq-labs/xorq/pull/2510)
- Pin serve and build-stability hashes in per-file snapshots by @mesejo in [#2513](https://github.com/xorq-labs/xorq/pull/2513)
- Re-bind a closed server's port with SO_REUSEADDR by @mesejo in [#2516](https://github.com/xorq-labs/xorq/pull/2516)
- Log generator handler errors and name a rejected input schema by @mesejo in [#2518](https://github.com/xorq-labs/xorq/pull/2518)
- Connect_env reads the environment when it connects by @mesejo in [#2530](https://github.com/xorq-labs/xorq/pull/2530)
- Convert time columns to datetime.time values by @mesejo in [#2393](https://github.com/xorq-labs/xorq/pull/2393)
- Write less to disk during a test run by @mesejo in [#2529](https://github.com/xorq-labs/xorq/pull/2529)
- Compare test_date_now against the UTC date by @mesejo in [#2523](https://github.com/xorq-labs/xorq/pull/2523)
- Execute table() against its own database and catalog by @mesejo in [#2535](https://github.com/xorq-labs/xorq/pull/2535)
- Ignore line endings when compose compares requirements.txt by @mesejo in [#2525](https://github.com/xorq-labs/xorq/pull/2525)
- Keep the snapshot pin through build and load by @mesejo in [#2536](https://github.com/xorq-labs/xorq/pull/2536)
- Bind a join chain's computed key left when joined to itself by @mesejo in [#2540](https://github.com/xorq-labs/xorq/pull/2540)
- Bind fields of an earlier join chain to the extended chain by @mesejo in [#2545](https://github.com/xorq-labs/xorq/pull/2545)
- Bind nullable memtable columns as Python scalars by @mesejo in [#2543](https://github.com/xorq-labs/xorq/pull/2543)
- Harden release.sh breaking-change check and argument handling

## [0.4.9] - 2026-10-20
### Details
#### Changed
- Judge pull requests against a same-runner baseline by @mesejo in [#2435](https://github.com/xorq-labs/xorq/pull/2435)
- Drop dead expected_tables from the xorq_datafusion conftest by @mesejo in [#2456](https://github.com/xorq-labs/xorq/pull/2456)
- Replace the common/utils conftest symlink with the three fixtures it uses by @mesejo in [#2468](https://github.com/xorq-labs/xorq/pull/2468)
- One psycopg batch loop for the vendored reader and the ADBC fallback by @mesejo in [#2469](https://github.com/xorq-labs/xorq/pull/2469)
- One default-binding rule for params when recording SQL by @mesejo in [#2475](https://github.com/xorq-labs/xorq/pull/2475)
- Compile date minus date to a day interval by @mesejo in [#2486](https://github.com/xorq-labs/xorq/pull/2486)
- Run refresh_schemas through replace_nodes by @mesejo in [#2490](https://github.com/xorq-labs/xorq/pull/2490)
- Start the gated pre-release publish from a release-* push by @mesejo in [#2379](https://github.com/xorq-labs/xorq/pull/2379)
- Describe the push-triggered release flow and recovery

#### Fixed
- Sort over a subquery when an output alias shadows a sort column by @mesejo in [#2444](https://github.com/xorq-labs/xorq/pull/2444)
- Order the outer select by the sort keys of its subquery by @mesejo in [#2452](https://github.com/xorq-labs/xorq/pull/2452)
- Join on a column selected over a join chain by @mesejo in [#2446](https://github.com/xorq-labs/xorq/pull/2446)
- Load unordered window functions nested in other ops by @mesejo in [#2445](https://github.com/xorq-labs/xorq/pull/2445)
- Weight CTE scans by reference count when sizing the stream cache by @mesejo in [#2454](https://github.com/xorq-labs/xorq/pull/2454)
- Spell out the columns of a star selection over a physical table by @mesejo in [#2455](https://github.com/xorq-labs/xorq/pull/2455)
- Refuse DISTINCT ordered by a column the projection drops by @mesejo in [#2451](https://github.com/xorq-labs/xorq/pull/2451)
- Skip output metrics when the output path is not a regular file by @mesejo in [#2453](https://github.com/xorq-labs/xorq/pull/2453)
- Round() keeps nulls and rounds ties away from zero by @mesejo in [#2459](https://github.com/xorq-labs/xorq/pull/2459)
- Make between yield null for a null operand by @mesejo in [#2460](https://github.com/xorq-labs/xorq/pull/2460)
- Postgres execute imports the vendored pandas converter by @mesejo in [#2461](https://github.com/xorq-labs/xorq/pull/2461)
- Round() keeps NA on nullable floats and rounds digit ties away from zero by @mesejo in [#2463](https://github.com/xorq-labs/xorq/pull/2463)
- Filter drops the rows of a null-bearing string predicate by @mesejo in [#2464](https://github.com/xorq-labs/xorq/pull/2464)
- Round(digits) converts integers once and survives digit counts outside the float range by @mesejo in [#2465](https://github.com/xorq-labs/xorq/pull/2465)
- A null string stays null through a negated predicate and the regex kernels by @mesejo in [#2467](https://github.com/xorq-labs/xorq/pull/2467)
- One ingest_kwargs route for ADBC options on read_csv and read_parquet by @mesejo in [#2462](https://github.com/xorq-labs/xorq/pull/2462)
- Leave the cache unbounded for a PARTITION BY-only window on duckdb by @mesejo in [#2471](https://github.com/xorq-labs/xorq/pull/2471)
- Key HTTP modification-time reads on ETag as well by @mesejo in [#2473](https://github.com/xorq-labs/xorq/pull/2473)
- Discover defaulted params behind into_backend when recording SQL by @Jah-yee in [#2375](https://github.com/xorq-labs/xorq/pull/2375)
- Bound the exchange error message so it fits gRPC's status metadata by @mesejo in [#2479](https://github.com/xorq-labs/xorq/pull/2479)
- Parse largestring, binaryview, unknown and geospatial from their own str() by @mesejo in [#2472](https://github.com/xorq-labs/xorq/pull/2472)
- Pin three fixes already on main for the issues they close by @mesejo in [#2482](https://github.com/xorq-labs/xorq/pull/2482)
- Pin fixes already on main for the issues they close by @mesejo in [#2483](https://github.com/xorq-labs/xorq/pull/2483)
- Resolve deferred reads when scanning a registered cross-backend table by @mesejo in [#2484](https://github.com/xorq-labs/xorq/pull/2484)
- Restore the UDF namespace when a scalar UDF is loaded from yaml by @mesejo in [#2477](https://github.com/xorq-labs/xorq/pull/2477)
- Pin that an empty UDF namespace writes no yaml key by @mesejo in [#2487](https://github.com/xorq-labs/xorq/pull/2487)
- Keep the named view so Table.sql resolves over into_backend and alias by @mesejo in [#2485](https://github.com/xorq-labs/xorq/pull/2485)
- Record attached databases in the profile so a build loads by @mesejo in [#2488](https://github.com/xorq-labs/xorq/pull/2488)
- Recognize truncated RemoteTable names in get_uid_prefix by @mesejo in [#2491](https://github.com/xorq-labs/xorq/pull/2491)
- Name pandas_df aggregate nodes from the stable UDF name by @mesejo in [#2489](https://github.com/xorq-labs/xorq/pull/2489)

#### Removed
- Delete small dead symbols by @mesejo in [#2439](https://github.com/xorq-labs/xorq/pull/2439)

## New Contributors
* @Jah-yee made their first contribution in [#2375](https://github.com/xorq-labs/xorq/pull/2375)
## [0.4.8] - 2026-10-15
### Details
#### Added
- Add hosted presigned content store by @dlovell in [#2403](https://github.com/xorq-labs/xorq/pull/2403)

#### Changed
- Drop _build_insert_template, identical to the base by @mesejo in [#2400](https://github.com/xorq-labs/xorq/pull/2400)
- Consolidate duplicated executor visits by @mesejo in [#2406](https://github.com/xorq-labs/xorq/pull/2406)
- Drop udf.py, import the vendored vectorized decorators by @mesejo in [#2423](https://github.com/xorq-labs/xorq/pull/2423)
- Drop from_dataframe, tests build the table via connect by @mesejo in [#2426](https://github.com/xorq-labs/xorq/pull/2426)
- Merge BasePandasBackend into Backend, delete dead members by @mesejo in [#2429](https://github.com/xorq-labs/xorq/pull/2429)
- Drop the cache and memtable hook overrides by @mesejo in [#2441](https://github.com/xorq-labs/xorq/pull/2441)
- Rebase reports a conflict as its own outcome by @mesejo in [#2349](https://github.com/xorq-labs/xorq/pull/2349)
  - A conflict is now returned as `RebaseStatus.CONFLICT` instead of raised, and `UnmatchedSourceError` exits 1 (was 4).

#### Fixed
- Key a CachedNode once, from the parent as written by @mesejo in [#2381](https://github.com/xorq-labs/xorq/pull/2381)
- Register the Table conversion under its real module path by @mesejo in [#2401](https://github.com/xorq-labs/xorq/pull/2401)
- Execute SelfReference, so Table.view() runs on pandas by @mesejo in [#2404](https://github.com/xorq-labs/xorq/pull/2404)
- Keep csv reader options out of the ADBC ingest call by @mesejo in [#2405](https://github.com/xorq-labs/xorq/pull/2405)
- Rank over a null key, honouring direction and null placement by @mesejo in [#2412](https://github.com/xorq-labs/xorq/pull/2412)
- Group_concat joins non-strings and skips nulls when filtered by @mesejo in [#2413](https://github.com/xorq-labs/xorq/pull/2413)
- Percent_rank is 0 on a single-row partition, not NaN by @mesejo in [#2410](https://github.com/xorq-labs/xorq/pull/2410)
- Cume_dist counts rows at or below the key, as SQL does by @mesejo in [#2411](https://github.com/xorq-labs/xorq/pull/2411)
- Rank-family window functions follow the window's order by @mesejo in [#2414](https://github.com/xorq-labs/xorq/pull/2414)
- Hoist the shared sqlite world fixture to conftest by @mesejo in [#2424](https://github.com/xorq-labs/xorq/pull/2424)
- Share the UDWF evaluators between both API tests by @mesejo in [#2425](https://github.com/xorq-labs/xorq/pull/2425)
- Import the udxf test helpers from the flight conftest by @mesejo in [#2428](https://github.com/xorq-labs/xorq/pull/2428)
- One fit_scaled fixture replaces fourteen inline pipeline fits by @mesejo in [#2427](https://github.com/xorq-labs/xorq/pull/2427)
- Has_operation reports reductions and visitor-handled ops by @mesejo in [#2431](https://github.com/xorq-labs/xorq/pull/2431)
- Drop_table(force=True) before the schema was ever read by @mesejo in [#2432](https://github.com/xorq-labs/xorq/pull/2432)
- TimestampTruncate and DateTruncate accept a scalar operand by @mesejo in [#2434](https://github.com/xorq-labs/xorq/pull/2434)
- Create_table(overwrite=True) drops the stale cached schema by @mesejo in [#2433](https://github.com/xorq-labs/xorq/pull/2433)
- One into_backend fan-out suite over duckdb and xorq_datafusion by @mesejo in [#2437](https://github.com/xorq-labs/xorq/pull/2437)
- Dedupe helpers copied between test modules by @mesejo in [#2438](https://github.com/xorq-labs/xorq/pull/2438)
- Test_into_backend stops shadowing the root pg fixture by @mesejo in [#2440](https://github.com/xorq-labs/xorq/pull/2440)
- One xorq connection fixture family in the root conftest by @mesejo in [#2442](https://github.com/xorq-labs/xorq/pull/2442)
- Drop dead fixture aliases, memoize executed frames, register the frame tables by @mesejo in [#2443](https://github.com/xorq-labs/xorq/pull/2443)

#### Removed
- Remove the downstream boring-semantic-layer workflow by @mesejo in [#2416](https://github.com/xorq-labs/xorq/pull/2416)
- Delete core test_numeric.py, a copy of the xorq_datafusion suite by @mesejo in [#2417](https://github.com/xorq-labs/xorq/pull/2417)
- Delete the test_filtering_join copy in test_execute by @mesejo in [#2418](https://github.com/xorq-labs/xorq/pull/2418)
- Delete four fixtures and a helper nothing requests by @mesejo in [#2419](https://github.com/xorq-labs/xorq/pull/2419)
- Delete the unreferenced pretrained_model fixture files by @mesejo in [#2420](https://github.com/xorq-labs/xorq/pull/2420)
- Delete the twelve scaler tests the parametrized one covers by @mesejo in [#2422](https://github.com/xorq-labs/xorq/pull/2422)
- Remove kernel entries dispatch can never reach by @mesejo in [#2436](https://github.com/xorq-labs/xorq/pull/2436)

## [0.4.7] - 2026-10-13
### Details
#### Added
- Add scripts/release.sh for steps 1-6 of the release flow by @mesejo in [#2378](https://github.com/xorq-labs/xorq/pull/2378)

#### Changed
- Restore autolabeler and label breaking changes by @mesejo in [#2364](https://github.com/xorq-labs/xorq/pull/2364)
- Match categories by title, label fork PRs by @mesejo in [#2366](https://github.com/xorq-labs/xorq/pull/2366)

#### Fixed
- Render compile() from a copy so shared sqlglot nodes are not mutated by @mesejo in [#2380](https://github.com/xorq-labs/xorq/pull/2380)
- Uniform type handling across read_csv and read_json by @mesejo in [#2368](https://github.com/xorq-labs/xorq/pull/2368)
- Stop TimestampBucket editing the shared offset node by @mesejo in [#2388](https://github.com/xorq-labs/xorq/pull/2388)
- Read_csv honours the schema deferred_read_csv records by @mesejo in [#2363](https://github.com/xorq-labs/xorq/pull/2363)
- Bucket offsets shift the date_bin origin forward by @mesejo in [#2389](https://github.com/xorq-labs/xorq/pull/2389)
- Read_csv accepts schema=, csv readers spell it once by @mesejo in [#2390](https://github.com/xorq-labs/xorq/pull/2390)
- CASE accepts conditions from nullable columns by @mesejo in [#2392](https://github.com/xorq-labs/xorq/pull/2392)
- Csv intervals convert integers apart from fractions by @mesejo in [#2391](https://github.com/xorq-labs/xorq/pull/2391)

## [0.4.6] - 2026-10-06
### Details
#### Changed
- Minimal Redshift backend over a psycopg baseline by @dlovell in [#2332](https://github.com/xorq-labs/xorq/pull/2332)
- Put the Unreleased placeholder in the git-cliff header by @mesejo in [#2376](https://github.com/xorq-labs/xorq/pull/2376)

#### Fixed
- Compile Redshift as Redshift, not as PostgreSQL by @dlovell in [#2333](https://github.com/xorq-labs/xorq/pull/2333)
- Refuse Redshift freshness keys and make its snapshot key schema-aware by @dlovell in [#2335](https://github.com/xorq-labs/xorq/pull/2335)
- Introspect through svv_all_columns, not pg_catalog by @dlovell in [#2336](https://github.com/xorq-labs/xorq/pull/2336)

## [0.4.5] - 2026-09-29
### Details
#### Added
- Add xorq catalog rebase by @mesejo in [#2346](https://github.com/xorq-labs/xorq/pull/2346)

#### Changed
- Apply the new xorq.dev Quarto theme by @mesejo in [#2328](https://github.com/xorq-labs/xorq/pull/2328)
- Refresh a loaded build over its drifted sources by @mesejo in [#2337](https://github.com/xorq-labs/xorq/pull/2337)
- New landing page + header parity with xorq.dev, social cards, mobile logo fix by @hussainsultan in [#2343](https://github.com/xorq-labs/xorq/pull/2343)

#### Fixed
- The GCS example and its CI path were never exercised by @dlovell in [#2334](https://github.com/xorq-labs/xorq/pull/2334)
- Give each cache writer its own temp path by @dlovell in [#2329](https://github.com/xorq-labs/xorq/pull/2329)
- Don't treat a failed introspection probe as a missing table by @dlovell in [#2330](https://github.com/xorq-labs/xorq/pull/2330)
- Pin that refresh leaves bundled sources as loaded by @mesejo in [#2344](https://github.com/xorq-labs/xorq/pull/2344)
- Clone() and the module-level connect() both raised TypeError by @dlovell in [#2345](https://github.com/xorq-labs/xorq/pull/2345)

## [0.4.4] - 2026-09-22
### Details
#### Added
- Add check-sources for database-table drift by @mesejo in [#2304](https://github.com/xorq-labs/xorq/pull/2304)

#### Changed
- Check-sources reports drift for file and object-store reads by @mesejo in [#2307](https://github.com/xorq-labs/xorq/pull/2307)
- Check-sources --json emits a machine-readable drift report by @mesejo in [#2312](https://github.com/xorq-labs/xorq/pull/2312)
- Read a source-drift report by @mesejo in [#2317](https://github.com/xorq-labs/xorq/pull/2317)

#### Fixed
- Reattach the one dead style pragma and gate style on the merge path by @mesejo in [#2278](https://github.com/xorq-labs/xorq/pull/2278)
- Keep check-sources from creating a database file by @mesejo in [#2306](https://github.com/xorq-labs/xorq/pull/2306)

## [0.4.3] - 2026-09-17
### Details
#### Added
- Add read_delta, fix the deltalake install hint by @mesejo in [#2289](https://github.com/xorq-labs/xorq/pull/2289)

#### Changed
- Drop dead xorq-style pragmas, ignore reformat in blame by @mesejo in [#2279](https://github.com/xorq-labs/xorq/pull/2279)
- Name the serialized node keys with enums by @mesejo in [#2302](https://github.com/xorq-labs/xorq/pull/2302)
- Read build dump files through one helper by @mesejo in [#2303](https://github.com/xorq-labs/xorq/pull/2303)
- Extract source leaves from an unloadable build record by @mesejo in [#2301](https://github.com/xorq-labs/xorq/pull/2301)

#### Fixed
- Drop pandas schema metadata on registration by @mesejo in [#2277](https://github.com/xorq-labs/xorq/pull/2277)
- Fix vale prose findings by @mesejo in [#2292](https://github.com/xorq-labs/xorq/pull/2292)

## [0.4.2] - 2026-09-10
### Details
#### Changed
- Correct three defects in the Release Flow steps by @dlovell in [#2272](https://github.com/xorq-labs/xorq/pull/2272)
- Make blame.ignoreRevsFile discoverable and automatic by @dlovell in [#2275](https://github.com/xorq-labs/xorq/pull/2275)
- Format with ruff by @ray1097 in [#2274](https://github.com/xorq-labs/xorq/pull/2274)

## New Contributors
* @ray1097 made their first contribution in [#2274](https://github.com/xorq-labs/xorq/pull/2274)

## [0.4.1] - 2026-09-01
### Details
#### Fixed
- Make cases deferrable by @hussainsultan in [#2265](https://github.com/xorq-labs/xorq/pull/2265)
- Declare packaging, numpy, pygments and xxhash as runtime dependencies by @dlovell in [#2268](https://github.com/xorq-labs/xorq/pull/2268)

## [0.4.0] - 2026-08-25
### Details
#### Added
- Add Xorq in 60 seconds README guide by @kannandreams in [#2256](https://github.com/xorq-labs/xorq/pull/2256)
- Add join/union commands for combining build artifacts and catalog entries by @dlovell in [#2258](https://github.com/xorq-labs/xorq/pull/2258)

#### Changed
- Declarative secret keys via Backend._secret_key_sources by @dlovell in [#2184](https://github.com/xorq-labs/xorq/pull/2184)
- Top up tier 2 from an imported backend's static _secret_keys by @dlovell in [#2226](https://github.com/xorq-labs/xorq/pull/2226)
- Update comparison section by @hussainsultan in [#2245](https://github.com/xorq-labs/xorq/pull/2245)

#### Fixed
- Surface exchange failures instead of hanging or returning empty by @dlovell in [#2231](https://github.com/xorq-labs/xorq/pull/2231)
- Drop MetricComputation.__module__ property so builds can load by @dlovell in [#2233](https://github.com/xorq-labs/xorq/pull/2233)
- Exclude FlightExpr/FlightUDXF names from the snapshot hash by @dlovell in [#2230](https://github.com/xorq-labs/xorq/pull/2230)
- **Breaking:** Failing splits abort the exchange — excepts_print_exc defaults to reraise by @dlovell in [#2242](https://github.com/xorq-labs/xorq/pull/2242)
- Record query relations in build metadata and order the SQL DAG from them by @hussainsultan in [#2225](https://github.com/xorq-labs/xorq/pull/2225)

## New Contributors
* @kannandreams made their first contribution in [#2256](https://github.com/xorq-labs/xorq/pull/2256)

## [0.3.39] - 2026-08-11
### Details
#### Changed
- Number ADRs by the pull request that adds them by @dlovell in [#2210](https://github.com/xorq-labs/xorq/pull/2210)
- **Breaking:** Fold the rule-set fingerprint into the build hash (every build-directory name moves; cache keys are unaffected) by @dlovell in [#2200](https://github.com/xorq-labs/xorq/pull/2200)
- Drop the allowlist entries #2200 has landed by @dlovell in [#2212](https://github.com/xorq-labs/xorq/pull/2212)
- Accept ADR-2210, and say what enforces it now by @dlovell in [#2218](https://github.com/xorq-labs/xorq/pull/2218)
- Update readme to consistently use the language around catalog by @hussainsultan in [#2209](https://github.com/xorq-labs/xorq/pull/2209)
- Cache the quartodoc reference instead of rebuilding it every run by @dlovell in [#2220](https://github.com/xorq-labs/xorq/pull/2220)

#### Fixed
- Report an allowlist entry that has done its job by @dlovell in [#2211](https://github.com/xorq-labs/xorq/pull/2211)

## [0.3.38] - 2026-08-06
### Details
#### Added
- Add `xorq catalog lineage` (--level, --node, --format) by @mesejo in [#2188](https://github.com/xorq-labs/xorq/pull/2188)

#### Changed
- Use commit.remote in git-cliff template by @mesejo in [#2186](https://github.com/xorq-labs/xorq/pull/2186)
- Unify opaque descent via OPAQUE_EDGES table by @mesejo in [#2177](https://github.com/xorq-labs/xorq/pull/2177)
- Pyarrow-version-stable canonical hashing of in-memory tables by @dlovell in [#2192](https://github.com/xorq-labs/xorq/pull/2192)
- Compact, boundary-aware lineage in expr metadata (XOR-363) by @mesejo in [#2185](https://github.com/xorq-labs/xorq/pull/2185)
- Fail loudly on unregistered Expr-bearing ops by @dlovell in [#2196](https://github.com/xorq-labs/xorq/pull/2196)
- Path-less Reads take identity from their registered normalize_method by @dlovell in [#2199](https://github.com/xorq-labs/xorq/pull/2199)

## [0.3.37] - 2026-07-28
### Details
#### Added
- Add catalog entry mutation actions by @hussainsultan in [#2175](https://github.com/xorq-labs/xorq/pull/2175)

#### Changed
- Backends declare their own secret keys (static) by @dlovell in [#2183](https://github.com/xorq-labs/xorq/pull/2183)
- Factor node content hash into shared helper by @mesejo in [#2176](https://github.com/xorq-labs/xorq/pull/2176)

## [0.3.36] - 2026-07-22
### Details
#### Changed
- Serialize TeeNode and its WriteThrough writer by @mesejo in [#2152](https://github.com/xorq-labs/xorq/pull/2152)

## [0.3.35] - 2026-07-21
### Details
#### Added
- Add lowest-direct floor-verification job and supporting tests by @mesejo in [#2154](https://github.com/xorq-labs/xorq/pull/2154)
- Add lightweight xorq bigquery backend by @mesejo in [#2158](https://github.com/xorq-labs/xorq/pull/2158)

#### Changed
- Route the Flight execution boundary through the transform passes (R3/P5) by @dlovell in [#2146](https://github.com/xorq-labs/xorq/pull/2146)
- Update bigquery backend and sql compiler to ibis 10.0.0 by @mesejo in [#2157](https://github.com/xorq-labs/xorq/pull/2157)
- Unify ExprDumper writes into WritePlan abstraction by @mesejo in [#2142](https://github.com/xorq-labs/xorq/pull/2142)
- Make TUI row limit configurable via XORQ_TUI_ROW_LIMIT by @mesejo in [#2169](https://github.com/xorq-labs/xorq/pull/2169)

#### Fixed
- Serialize Read.normalize_method by name, not cloudpickle by @dlovell in [#2159](https://github.com/xorq-labs/xorq/pull/2159)
- Emit remote_table.replace even when the reader-count is empty by @dlovell in [#2161](https://github.com/xorq-labs/xorq/pull/2161)
- Clear error when the driver cannot bulk ingest by @ghoersti in [#2171](https://github.com/xorq-labs/xorq/pull/2171)
- Translate all ADBC error classes on ingest-capability probe by @mesejo in [#2172](https://github.com/xorq-labs/xorq/pull/2172)
- Cover cataloging bigquery-backed expressions by @mesejo in [#2173](https://github.com/xorq-labs/xorq/pull/2173)

## [0.3.34] - 2026-07-14
### Details
#### Changed
- Bump xorq-datafusion to 0.2.10 by @mesejo in [#2141](https://github.com/xorq-labs/xorq/pull/2141)
- Expose cache pin/unpin for builds and catalog entries by @dlovell in [#2117](https://github.com/xorq-labs/xorq/pull/2117)
- Unify resource-scope ownership across transform passes by @dlovell in [#2138](https://github.com/xorq-labs/xorq/pull/2138)
- Declarative pass driver for _transform_expr (R2) by @dlovell in [#2139](https://github.com/xorq-labs/xorq/pull/2139)
- P4 pure-pass fusion, remote-pass guard, and produces_resources ownership gate by @dlovell in [#2144](https://github.com/xorq-labs/xorq/pull/2144)
- Raise pyarrow/pandas floor; drop pyarrow-hotfix by @mesejo in [#2153](https://github.com/xorq-labs/xorq/pull/2153)

#### Fixed
- Refresh entries by @hussainsultan in [#2143](https://github.com/xorq-labs/xorq/pull/2143)
- Resolve relocated reads on the fuse/bind execute path by @dlovell in [#2137](https://github.com/xorq-labs/xorq/pull/2137)

## [0.3.33] - 2026-07-07
### Details
#### Added
- Support unencrypted keypairs (empty passphrase) by @ghoersti in [#2134](https://github.com/xorq-labs/xorq/pull/2134)

#### Changed
- Freeze-time cache pinning by @dlovell in [#2111](https://github.com/xorq-labs/xorq/pull/2111)
- Extract xorq_datafusion and databricks impls into submodules (#2066 phase 2) by @mesejo in [#2123](https://github.com/xorq-labs/xorq/pull/2123)
- ADR-0015 build-hash/cache-hash split by @dlovell in [#2097](https://github.com/xorq-labs/xorq/pull/2097)
- Standardize __all__, drop @public (#2066 phase 3) by @mesejo in [#2140](https://github.com/xorq-labs/xorq/pull/2140)
- Replace cityhash with stdlib hashlib in hash udf by @mesejo in [#2136](https://github.com/xorq-labs/xorq/pull/2136)

#### Fixed
- Guard decimal precision in file-table schema component by @mesejo in [#2130](https://github.com/xorq-labs/xorq/pull/2130)
- Skip empty commits; unify commit_context by @dlovell in [#2132](https://github.com/xorq-labs/xorq/pull/2132)

## [0.3.32] - 2026-06-30
### Details
#### Added
- Add UDF system explanation page by @mesejo in [#2118](https://github.com/xorq-labs/xorq/pull/2118)
- Add __all__ to large __init__.py modules (#2066 phase 1) by @mesejo in [#2116](https://github.com/xorq-labs/xorq/pull/2116)

#### Changed
- Replace SafeTee with batchcorder StreamCache by @mesejo in [#1977](https://github.com/xorq-labs/xorq/pull/1977)
- Derive scheme subsets from canonical REMOTE_SCHEMES by @mesejo in [#2115](https://github.com/xorq-labs/xorq/pull/2115)

#### Fixed
- Fix per-keypress catalog navigation lag (XOR-306) by @mesejo in [#2098](https://github.com/xorq-labs/xorq/pull/2098)
- Fix overwrite-mode insert for pyiceberg 0.11 by @mesejo in [#2114](https://github.com/xorq-labs/xorq/pull/2114)
- Make tee suppression tests deterministic, drop read-ahead bet by @dlovell in [#2126](https://github.com/xorq-labs/xorq/pull/2126)

## [0.3.31] - 2026-06-24
### Details
#### Added
- Add TeeNode for deferred sinks by @mesejo in [#2089](https://github.com/xorq-labs/xorq/pull/2089)
- Add Claude Code plugin guide by @ghoersti in [#2104](https://github.com/xorq-labs/xorq/pull/2104)

#### Changed
- Defer pyarrow, logging_utils, and gitpython by @dlovell in [#2078](https://github.com/xorq-labs/xorq/pull/2078)
- Phase 2a — fix misplaced pages, move reference out of concepts by @mesejo in [#2080](https://github.com/xorq-labs/xorq/pull/2080)
- Expand explanation stubs by @mesejo in [#2084](https://github.com/xorq-labs/xorq/pull/2084)
- Make git-annex an optional dependency by @dlovell in [#2090](https://github.com/xorq-labs/xorq/pull/2090)
- Phase 3 polish — landing routing table, concept cross-links, orphan fix by @mesejo in [#2092](https://github.com/xorq-labs/xorq/pull/2092)
- WAP (write-audit-publish) library by @dlovell in [#2095](https://github.com/xorq-labs/xorq/pull/2095)

#### Fixed
- Uncached strips caches nested in Flight/UDF opaque sub-exprs by @dlovell in [#2081](https://github.com/xorq-labs/xorq/pull/2081)
- Execution pipeline descends into opaque sub-exprs by @dlovell in [#2082](https://github.com/xorq-labs/xorq/pull/2082)
- Move cityhash to sqlite optional-dependency group by @dlovell in [#2091](https://github.com/xorq-labs/xorq/pull/2091)
- Register dasher normalizers for sklearn param-validation types by @dlovell in [#2093](https://github.com/xorq-labs/xorq/pull/2093)
- Single-pass lowering for asof_join by @mesejo in [#2086](https://github.com/xorq-labs/xorq/pull/2086)
- Use multi-batch sources for early-stop guarantees by @dlovell in [#2106](https://github.com/xorq-labs/xorq/pull/2106)
- Serialize DrainingIterator advancement to fix drain=True race by @dlovell in [#2107](https://github.com/xorq-labs/xorq/pull/2107)

#### Removed
- Remove unused hotfix_utils module by @dlovell in [#2079](https://github.com/xorq-labs/xorq/pull/2079)

## [0.3.30] - 2026-06-16
### Details
#### Added
- Add relocatable reads support by @dlovell in [#2070](https://github.com/xorq-labs/xorq/pull/2070)
- Add file_utils.file_digest coverage by @dlovell in [#2075](https://github.com/xorq-labs/xorq/pull/2075)
- Add 'catalog as executable memory' explanation by @mesejo in [#2034](https://github.com/xorq-labs/xorq/pull/2034)

#### Changed
- Dedup tutorials, split caching docs, clean stale artifacts by @mesejo in [#2050](https://github.com/xorq-labs/xorq/pull/2050)
- Accept zip files in `xorq run` and `xorq uv run` by @dlovell in [#2041](https://github.com/xorq-labs/xorq/pull/2041)
- Centralize StrEnum compat shim and enum modules by @dlovell in [#2054](https://github.com/xorq-labs/xorq/pull/2054)
- Lazy-load SQL compilers, OpenTelemetry SDK, and pyarrow by @dlovell in [#2062](https://github.com/xorq-labs/xorq/pull/2062)
- Update xorq-style to ~=0.3.0 by @dlovell in [#2076](https://github.com/xorq-labs/xorq/pull/2076)
- Extract file_digest into standalone file_utils module by @dlovell in [#2061](https://github.com/xorq-labs/xorq/pull/2061)
- Hoist deferred imports after enum extraction by @dlovell in [#2056](https://github.com/xorq-labs/xorq/pull/2056)
- Defer heavy imports for 10x faster import by @dlovell in [#2059](https://github.com/xorq-labs/xorq/pull/2059)
- Drive working_with_the_catalog from the CLI by @mesejo in [#2031](https://github.com/xorq-labs/xorq/pull/2031)

#### Fixed
- Retry pins metadata fetch and enable fsspec cache by @dlovell in [#2040](https://github.com/xorq-labs/xorq/pull/2040)
- Yaml roundtrip cache key for aggudf by @hussainsultan in [#2068](https://github.com/xorq-labs/xorq/pull/2068)
- Cache dir nested remote expr by @hussainsultan in [#2069](https://github.com/xorq-labs/xorq/pull/2069)

## [0.3.29] - 2026-06-09
### Details
#### Added
- Add --no-sync option to compose for parity with add by @hussainsultan in [#2022](https://github.com/xorq-labs/xorq/pull/2022)
- Add expression-types and pins pages by @mesejo in [#2020](https://github.com/xorq-labs/xorq/pull/2020)
- Add contract docstring + str type to tokenized by @mesejo in [#2036](https://github.com/xorq-labs/xorq/pull/2036)
- Add get-started-with-xorq-init tutorial by @mesejo in [#2032](https://github.com/xorq-labs/xorq/pull/2032)
- Add the 5 missing how-to guides by @mesejo in [#2044](https://github.com/xorq-labs/xorq/pull/2044)
- Add __main__ guard to catalog CLI by @dlovell in [#2047](https://github.com/xorq-labs/xorq/pull/2047)

#### Changed
- Generate the CLI reference from Click commands by @mesejo in [#2033](https://github.com/xorq-labs/xorq/pull/2033)
- Generate llms.txt and llms-full.txt from docs config by @mesejo in [#2042](https://github.com/xorq-labs/xorq/pull/2042)
- Upgrade xorq-style to 0.2.0 by @dlovell in [#2048](https://github.com/xorq-labs/xorq/pull/2048)
- Enable DTZ ruff rules for timezone safety by @dlovell in [#2043](https://github.com/xorq-labs/xorq/pull/2043)
- Replace fqn() imports with string literals by @dlovell in [#2053](https://github.com/xorq-labs/xorq/pull/2053)

#### Fixed
- Fix fragmented coverage reporting and scope flags to paths by @mesejo in [#1968](https://github.com/xorq-labs/xorq/pull/1968)
- Wait for all CI jobs before posting status checks by @dlovell in [#2049](https://github.com/xorq-labs/xorq/pull/2049)
- Drop Alias wrapper on NamedScalarParameter placeholder by @dlovell in [#2039](https://github.com/xorq-labs/xorq/pull/2039)

## [0.3.28] - 2026-06-02
### Details
#### Added
- Add documentation linter script by @mesejo in [#2011](https://github.com/xorq-labs/xorq/pull/2011)

#### Changed
- Drop unneeded duckdb extra from tutorial by @paddymul in [#1980](https://github.com/xorq-labs/xorq/pull/1980)
- Update GitHub Actions to node24 runtime by @mesejo in [#2001](https://github.com/xorq-labs/xorq/pull/2001)
- Move geoarrow-types to geospatial extra, drop envyaml/pythran by @mesejo in [#1964](https://github.com/xorq-labs/xorq/pull/1964)
- Bump xorq-style to ~=0.1.3 by @dlovell in [#2009](https://github.com/xorq-labs/xorq/pull/2009)
- Updates xorq_templates_hash by @mesejo in [#1978](https://github.com/xorq-labs/xorq/pull/1978)

#### Fixed
- Hyphenate unbind options and improve test quality by @dlovell in [#1994](https://github.com/xorq-labs/xorq/pull/1994)
- Probe inner xorq for hyphenated unbind flags by @dlovell in [#2006](https://github.com/xorq-labs/xorq/pull/2006)
- Build emit path file by @hussainsultan in [#1999](https://github.com/xorq-labs/xorq/pull/1999)
- Install per-call dasher memos in normalization_context by @dlovell in [#2014](https://github.com/xorq-labs/xorq/pull/2014)
- Use wheel on darwin by @hussainsultan in [#2013](https://github.com/xorq-labs/xorq/pull/2013)

## [0.3.27] - 2026-05-26
### Details
#### Added
- Add expr_metadata and compute_expr_token by @dlovell in [#1990](https://github.com/xorq-labs/xorq/pull/1990)
- Add uv run-unbound end-to-end roundtrip tests by @dlovell in [#1992](https://github.com/xorq-labs/xorq/pull/1992)
- Add Claude Code style enforcement hook by @dlovell in [#1993](https://github.com/xorq-labs/xorq/pull/1993)

#### Changed
- Shared Click decorators, runner hierarchy, and uv parity commands by @dlovell in [#1962](https://github.com/xorq-labs/xorq/pull/1962)
- Serve-unbound command and uv run-cached test by @dlovell in [#1987](https://github.com/xorq-labs/xorq/pull/1987)
- Skip tests for devcontainer-only PRs by @dlovell in [#1984](https://github.com/xorq-labs/xorq/pull/1984)
- Cosmetic cleanups split out from dasher migration by @dlovell in [#1991](https://github.com/xorq-labs/xorq/pull/1991)

#### Fixed
- Make file handler resilient and log path configurable by @dlovell in [#1967](https://github.com/xorq-labs/xorq/pull/1967)
- Lock host worktrees to prevent container-side prune by @dlovell in [#1974](https://github.com/xorq-labs/xorq/pull/1974)
- Harden read_record_batches and tighten types by @mesejo in [#1981](https://github.com/xorq-labs/xorq/pull/1981)
- Tolerate extra columns in read_record_batches by @mesejo in [#1995](https://github.com/xorq-labs/xorq/pull/1995)

#### Removed
- Remove in-repo devcontainer, point to xorq-labs/devcontainer by @dlovell in [#1996](https://github.com/xorq-labs/xorq/pull/1996)
- Remove unused 24MB parquet file to speed up clones by @dlovell in [#1997](https://github.com/xorq-labs/xorq/pull/1997)

## [0.3.26] - 2026-05-22
### Details
#### Added
- Add version visibility to CLI and run metadata

#### Changed
- Configure coverage reporting
- Rewrite README as executable memory system

#### Fixed
- Pin griffe<2.0 to fix quartodoc compatibility

## [0.3.25] - 2026-05-19
### Details
#### Added
- Add parse_bool_env for consistent env var parsing by @dlovell in [#1949](https://github.com/xorq-labs/xorq/pull/1949)

#### Changed
- Skip docs-only PRs via paths-filter, always run on push to main by @mesejo in [#1947](https://github.com/xorq-labs/xorq/pull/1947)
- PEP 723 inline metadata for single-script builds by @dlovell in [#1956](https://github.com/xorq-labs/xorq/pull/1956)
- Flatten DataFusionBackend inheritance by @mesejo in [#1869](https://github.com/xorq-labs/xorq/pull/1869)
- Joint uv wheel resolution for compose and run by @hussainsultan in [#1938](https://github.com/xorq-labs/xorq/pull/1938)

#### Fixed
- Default to uv --link-mode hardlink on macOS by @paddymul in [#1946](https://github.com/xorq-labs/xorq/pull/1946)
- Bump xorq-datafusion 0.2.5 >> 0.2.7 to fix Py_Finalize hang by @mesejo in [#1952](https://github.com/xorq-labs/xorq/pull/1952)
- Surface stderr/stdout in uv_tool_run failures by @dlovell in [#1957](https://github.com/xorq-labs/xorq/pull/1957)
- Drop None attribute values from RunLogger.log_span_event by @paddymul in [#1944](https://github.com/xorq-labs/xorq/pull/1944)
- Start GizmoSQL via gizmosql PyPI package, drop Docker by @prmoore77 in [#1936](https://github.com/xorq-labs/xorq/pull/1936)

#### Removed
- **Breaking:** Remove `xorq_datafusion.Backend.truncate_table` — DataFusion does not implement DELETE DML; method was a silent no-op
- **Breaking:** Remove `xorq_datafusion.Backend.read_postgres` — `database` parameter was silently ignored due to `_from_url` overwriting kwargs; no callers found in codebase
- **Breaking:** Narrow `xorq_datafusion.Backend.register_table_provider` source parameter to `ir.Table` — prior broad annotation (`str | Path | pa.Table | ...`) was never implemented; only `ir.Table` was ever handled

## [0.3.24] - 2026-05-12
### Details
#### Added
- Add replay --rebuild to regenerate entries under current code by @dlovell in [#1847](https://github.com/xorq-labs/xorq/pull/1847)
- Add expr_builder to KIND_ORDER, bump bsl 3.13 by @ghoersti in [#1943](https://github.com/xorq-labs/xorq/pull/1943)

#### Changed
- Split expression tokens into data and structural components by @Barre in [#1884](https://github.com/xorq-labs/xorq/pull/1884)

#### Fixed
- Single-remote constraint + push rejection (#1898, ADR-0011) by @paddymul in [#1899](https://github.com/xorq-labs/xorq/pull/1899)
- Conflict-matrix pull resolution for catalog.pull (#1886 Bug B) by @paddymul in [#1902](https://github.com/xorq-labs/xorq/pull/1902)

#### Removed
- **Breaking:** Remove quickgrove integration by @mesejo in [#1935](https://github.com/xorq-labs/xorq/pull/1935)
- Remove "Coming soon" stubs and broken links by @paddymul in [#1928](https://github.com/xorq-labs/xorq/pull/1928)

## New Contributors
* @Barre made their first contribution in [#1884](https://github.com/xorq-labs/xorq/pull/1884)

## [0.3.23] - 2026-05-07
### Details
#### Added
- Add `xorq catalog show <name|alias>` for entry metadata by @hussainsultan in [#1918](https://github.com/xorq-labs/xorq/pull/1918)
- Add bsl and thrift overrides for darwin by @hussainsultan in [#1925](https://github.com/xorq-labs/xorq/pull/1925)

#### Changed
- Catalog visual polish + configurable panels by @hussainsultan in [#1896](https://github.com/xorq-labs/xorq/pull/1896)
- BSL semantic catalog + working-with-catalog tutorials (redo of #1878) by @paddymul in [#1920](https://github.com/xorq-labs/xorq/pull/1920)
- Update dependency gitpython to v3.1.49 [security] by @renovate[bot] in [#1930](https://github.com/xorq-labs/xorq/pull/1930)
- Update dependency pip to v26.1 [security] by @renovate[bot] in [#1926](https://github.com/xorq-labs/xorq/pull/1926)

#### Fixed
- Preserve tag_metadata structure in lineage DAG by @hussainsultan in [#1931](https://github.com/xorq-labs/xorq/pull/1931)

## [0.3.22] - 2026-05-05
### Details
#### Added
- Add devcontainer with worktree support by @dlovell in [#1859](https://github.com/xorq-labs/xorq/pull/1859)
- Add interactive expression composition to DataViewScreen by @hussainsultan in [#1808](https://github.com/xorq-labs/xorq/pull/1808)
- Add BSL semantic catalog + catalog collaboration tutorials by @paddymul in [#1878](https://github.com/xorq-labs/xorq/pull/1878)
- Add downstream BSL compatibility check by @dlovell in [#1915](https://github.com/xorq-labs/xorq/pull/1915)

#### Changed
- Cache test data, quarto, npm and start only postgres by @mesejo in [#1882](https://github.com/xorq-labs/xorq/pull/1882)
- Replace SSH socket bind-mount with socat TCP bridge by @dlovell in [#1893](https://github.com/xorq-labs/xorq/pull/1893)
- Consolidate default backend to xorq_datafusion by @mesejo in [#1866](https://github.com/xorq-labs/xorq/pull/1866)
- Split test_cli.py by @mesejo in [#1871](https://github.com/xorq-labs/xorq/pull/1871)
- Log subprocess errors to xorq.log by @hussainsultan in [#1872](https://github.com/xorq-labs/xorq/pull/1872)
- Namespace annex fileprefix by remote name + UUID by @dlovell in [#1895](https://github.com/xorq-labs/xorq/pull/1895)
- Update dependency notebook to v7.5.6 [security] by @renovate[bot] in [#1905](https://github.com/xorq-labs/xorq/pull/1905)
- Update dependency ruff to v0.15.12 by @renovate[bot] in [#1907](https://github.com/xorq-labs/xorq/pull/1907)
- Tokenize-tolerant normalize_read via read_path by @dlovell in [#1917](https://github.com/xorq-labs/xorq/pull/1917)
- Update dependency pre-commit to v4.6.0 by @renovate[bot] in [#1909](https://github.com/xorq-labs/xorq/pull/1909)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.15.12 by @renovate[bot] in [#1912](https://github.com/xorq-labs/xorq/pull/1912)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.11.8 by @renovate[bot] in [#1913](https://github.com/xorq-labs/xorq/pull/1913)
- Move catalog tests to dedicated parallel workflow by @mesejo in [#1903](https://github.com/xorq-labs/xorq/pull/1903)
- Portable project/ layout, lib/ extraction, host bridge by @dlovell in [#1922](https://github.com/xorq-labs/xorq/pull/1922)
- Remove `_sources` bookkeeping from `xorq_datafusion` backend; cross-backend registration now flows through `into_backend` / `RemoteTable` by @mesejo in [#1867](https://github.com/xorq-labs/xorq/pull/1867)

#### Fixed
- Quickstart docs issues by @mesejo in [#1881](https://github.com/xorq-labs/xorq/pull/1881)
- Snapshot strategy uses path identity by @mesejo in [#1861](https://github.com/xorq-labs/xorq/pull/1861)
- Guard annex branch push when branch is missing by @dlovell in [#1892](https://github.com/xorq-labs/xorq/pull/1892)
- Eliminate shared volume ownership warning by @dlovell in [#1897](https://github.com/xorq-labs/xorq/pull/1897)
- Close flock fd before spawning socat SSH forwarder by @dlovell in [#1904](https://github.com/xorq-labs/xorq/pull/1904)
- Raise informative ValueError for unknown backend by @dlovell in [#1914](https://github.com/xorq-labs/xorq/pull/1914)
- Replace deprecated nix_direnv_watch_file with watch_file by @dlovell in [#1916](https://github.com/xorq-labs/xorq/pull/1916)

#### Removed
- Remove codspeed by @mesejo in [#1923](https://github.com/xorq-labs/xorq/pull/1923)
- **Breaking:** Remove `xo.read_postgres` from the public API. Use `postgres_con.table(name).into_backend(xo.connect())` instead by @mesejo in [#1867](https://github.com/xorq-labs/xorq/pull/1867)

## [0.3.21] - 2026-04-28
### Details
#### Added
- Add `run-cached` command mirroring `xorq run-cached` by @hussainsultan in [#1841](https://github.com/xorq-labs/xorq/pull/1841)
- Add tests for catalog run-cached by @hussainsultan in [#1862](https://github.com/xorq-labs/xorq/pull/1862)

#### Changed
- Run examples once by @mesejo in [#1865](https://github.com/xorq-labs/xorq/pull/1865)
- Cache strategies, storage, and backend invalidation by @paddymul in [#1836](https://github.com/xorq-labs/xorq/pull/1836)
- Make new-worktree project-agnostic by @dlovell in [#1870](https://github.com/xorq-labs/xorq/pull/1870)
- Update dependency gitpython to v3.1.47 [security] by @renovate[bot] in [#1874](https://github.com/xorq-labs/xorq/pull/1874)

#### Fixed
- Wire RotatingFileHandler so xorq.log actually rotates by @dlovell in [#1857](https://github.com/xorq-labs/xorq/pull/1857)
- Preserve symlinks when copying envrc secrets by @dlovell in [#1854](https://github.com/xorq-labs/xorq/pull/1854)
- Copy .gitignore instead of symlinking by @dlovell in [#1863](https://github.com/xorq-labs/xorq/pull/1863)
- Validate required fields before constructing RemoteConfig by @dlovell in [#1780](https://github.com/xorq-labs/xorq/pull/1780)
- Make Annex.env hashable for TUI cache compatibility by @dlovell in [#1868](https://github.com/xorq-labs/xorq/pull/1868)
- Raise informative ValueError for unknown backend by @dlovell in [#1875](https://github.com/xorq-labs/xorq/pull/1875)
- Improve code contrast, syntax highlighting, and config correctness by @mesejo in [#1860](https://github.com/xorq-labs/xorq/pull/1860)

## [0.3.20] - 2026-04-21
### Details
#### Added
- Add DataBricks backend by @mesejo in [#1803](https://github.com/xorq-labs/xorq/pull/1803)
- Add ADR template by @dlovell in [#1817](https://github.com/xorq-labs/xorq/pull/1817)
- Add ADR-0006 on read_kwargs hash_path/read_path split by @dlovell in [#1838](https://github.com/xorq-labs/xorq/pull/1838)
- Add -p/--params to `catalog run` by @hussainsultan in [#1840](https://github.com/xorq-labs/xorq/pull/1840)

#### Changed
- Update dependency requests to v2.33.0 [security] by @renovate[bot] in [#1815](https://github.com/xorq-labs/xorq/pull/1815)
- Update dependency uv to v0.11.6 [security] by @renovate[bot] in [#1807](https://github.com/xorq-labs/xorq/pull/1807)
- CLI-settable default catalog by @dlovell in [#1828](https://github.com/xorq-labs/xorq/pull/1828)
- Drop BSL builtin tag handler, rely on entry-point discovery… by @ghoersti in [#1827](https://github.com/xorq-labs/xorq/pull/1827)
- Rename backend to xorq-datafusion by @hussainsultan in [#1837](https://github.com/xorq-labs/xorq/pull/1837)
- Compute synthetic cache keys for uncached expressions (XOR-284) by @mesejo in [#1787](https://github.com/xorq-labs/xorq/pull/1787)
- Template-clone fixtures to cut annex test setup by @dlovell in [#1843](https://github.com/xorq-labs/xorq/pull/1843)
- Bump orjson from 3.11.4 to 3.11.6 by @dependabot[bot] in [#1845](https://github.com/xorq-labs/xorq/pull/1845)
- Build wheel directly instead of sdist by @dlovell in [#1790](https://github.com/xorq-labs/xorq/pull/1790)
- Bump pyasn1 from 0.6.2 to 0.6.3 by @dependabot[bot] in [#1846](https://github.com/xorq-labs/xorq/pull/1846)
- Rename xorq backend to xorq_datafusion by @mesejo in [#1851](https://github.com/xorq-labs/xorq/pull/1851)

#### Fixed
- Resolve ParquetCache "relation already exists" by @mesejo in [#1823](https://github.com/xorq-labs/xorq/pull/1823)
- Use except_ in sge.Star to emit EXCLUDE clauses by @hussainsultan in [#1839](https://github.com/xorq-labs/xorq/pull/1839)
- Portable deferred reads via read_path/hash_path by @dlovell in [#1832](https://github.com/xorq-labs/xorq/pull/1832)
- Use xorq-datafusion in SnapshotStrategy.normalize_backend by @mesejo in [#1842](https://github.com/xorq-labs/xorq/pull/1842)
- Reduce false positives in benchmark by @mesejo in [#1844](https://github.com/xorq-labs/xorq/pull/1844)
- Invalidate on file changes for DuckDB and DataFusion by @mesejo in [#1833](https://github.com/xorq-labs/xorq/pull/1833)
- Deterministic catalog entry zip bytes by @dlovell in [#1852](https://github.com/xorq-labs/xorq/pull/1852)

#### Removed
- Remove xo.read_csv and xo.read_parquet from top-level API by @mesejo in [#1834](https://github.com/xorq-labs/xorq/pull/1834)
- Remove read_csv and read_parquet from API reference by @mesejo in [#1848](https://github.com/xorq-labs/xorq/pull/1848)

## [0.3.19] - 2026-04-14
### Details
#### Added
- Add databricks workflow by @mesejo in [#1804](https://github.com/xorq-labs/xorq/pull/1804)
- Add cache_keys to ExprMetadata (XOR-281) by @mesejo in [#1783](https://github.com/xorq-labs/xorq/pull/1783)
- Add faulthandler_timeout, verbose output, and step timeout by @dlovell in [#1811](https://github.com/xorq-labs/xorq/pull/1811)
- Add DataViewScreen for full-screen data exploration by @hussainsultan in [#1797](https://github.com/xorq-labs/xorq/pull/1797)

#### Changed
- Replace flat chain with full DAG data model by @hussainsultan in [#1788](https://github.com/xorq-labs/xorq/pull/1788)
- Loose attrs by @mesejo in [#1496](https://github.com/xorq-labs/xorq/pull/1496)
- Replace catalog DataTable with Tree widget and add view switching by @hussainsultan in [#1791](https://github.com/xorq-labs/xorq/pull/1791)
- Split uv into its own subcommand group (XOR-287) by @mesejo in [#1818](https://github.com/xorq-labs/xorq/pull/1818)
- Update dependency cryptography to v46.0.7 [security] by @renovate[bot] in [#1814](https://github.com/xorq-labs/xorq/pull/1814)
- Update dependency pytest to v9.0.3 [security] by @renovate[bot] in [#1822](https://github.com/xorq-labs/xorq/pull/1822)

#### Fixed
- Include env_templates in wheel, fallback in otel_utils by @dlovell in [#1785](https://github.com/xorq-labs/xorq/pull/1785)
- SnapshotStrategy fails with HashingTagNode by @mesejo in [#1786](https://github.com/xorq-labs/xorq/pull/1786)
- Clean up dependency declarations by @dlovell in [#1796](https://github.com/xorq-labs/xorq/pull/1796)
- Worktree setup improvements by @dlovell in [#1795](https://github.com/xorq-labs/xorq/pull/1795)
- Skip _MISSING sentinel when binding default params by @hussainsultan in [#1793](https://github.com/xorq-labs/xorq/pull/1793)
- Prevent hang when annex content is missing with no remote by @dlovell in [#1812](https://github.com/xorq-labs/xorq/pull/1812)
- Collector probe by @ghoersti in [#1813](https://github.com/xorq-labs/xorq/pull/1813)
- Handle missing parent dirs in worktree setup/cleanup by @dlovell in [#1806](https://github.com/xorq-labs/xorq/pull/1806)

#### Removed
- Remove CLAUDE.md by @mesejo in [#1802](https://github.com/xorq-labs/xorq/pull/1802)

## [0.3.18] - 2026-04-07
### Details
#### Added
- Add embed-readonly command to verify and embed read-on… by @dlovell in [#1779](https://github.com/xorq-labs/xorq/pull/1779)
- Add RunLogger to run_cached_command and catalog run by @hussainsultan in [#1778](https://github.com/xorq-labs/xorq/pull/1778)

#### Changed
- CatalogBackend abstraction with optional git-annex by @dlovell in [#1752](https://github.com/xorq-labs/xorq/pull/1752)
- Parquet embedded provenance by @hussainsultan in [#1777](https://github.com/xorq-labs/xorq/pull/1777)
- Lazygit-style horizontal layout with SQL, info, and inline panels by @hussainsultan in [#1755](https://github.com/xorq-labs/xorq/pull/1755)
- Replay, annex target support, and enableremote fixes by @dlovell in [#1774](https://github.com/xorq-labs/xorq/pull/1774)
- Overhaul sdist build pipeline by @dlovell in [#1781](https://github.com/xorq-labs/xorq/pull/1781)
- Defer sklearn import in translate.py by @dlovell in [#1792](https://github.com/xorq-labs/xorq/pull/1792)
- Update actions/create-github-app-token action to v2.2.2 by @renovate[bot] in [#1766](https://github.com/xorq-labs/xorq/pull/1766)
- Update codecov/codecov-action action to v5.5.4 by @renovate[bot] in [#1767](https://github.com/xorq-labs/xorq/pull/1767)
- Update dependency codespell to v2.4.2 by @renovate[bot] in [#1768](https://github.com/xorq-labs/xorq/pull/1768)
- Update dependency requests to v2.33.0 [security] by @renovate[bot] in [#1751](https://github.com/xorq-labs/xorq/pull/1751)
- Update pre-commit hook codespell-project/codespell to v2.4.2 by @renovate[bot] in [#1771](https://github.com/xorq-labs/xorq/pull/1771)
- Update dependency ruff to v0.15.9 by @renovate[bot] in [#1770](https://github.com/xorq-labs/xorq/pull/1770)
- Update pre-commit hook rhysd/actionlint to v1.7.12 by @renovate[bot] in [#1772](https://github.com/xorq-labs/xorq/pull/1772)

#### Fixed
- Use namespace-aware table lookup in cross-database expr building by @dlovell in [#1773](https://github.com/xorq-labs/xorq/pull/1773)
- Git-annex on darwin by @hussainsultan in [#1776](https://github.com/xorq-labs/xorq/pull/1776)

## [0.3.17] - 2026-03-31
### Details
#### Added
- Add bind(), ExprComposer, and Catalog.source/bind by @dlovell in [#1748](https://github.com/xorq-labs/xorq/pull/1748)
- Add ExprComposer.from_expr to recover composer from ta… by @dlovell in [#1750](https://github.com/xorq-labs/xorq/pull/1750)
- Add worktree helper script and envrcs documentation by @dlovell in [#1760](https://github.com/xorq-labs/xorq/pull/1760)
- Add xorq param by @mesejo in [#1747](https://github.com/xorq-labs/xorq/pull/1747)

#### Changed
- Load expr lazily by @mesejo in [#1720](https://github.com/xorq-labs/xorq/pull/1720)
- Simplify xorq run, use match in replace_cache_table by @dlovell in [#1745](https://github.com/xorq-labs/xorq/pull/1745)
- Extract replace_unbound utility and simplify exchanger by @dlovell in [#1742](https://github.com/xorq-labs/xorq/pull/1742)
- Hoist work outside sync context in _add_zip by @dlovell in [#1756](https://github.com/xorq-labs/xorq/pull/1756)
- Use pyyaml-12 by @mesejo in [#1718](https://github.com/xorq-labs/xorq/pull/1718)
- Compose and run commands by @hussainsultan in [#1753](https://github.com/xorq-labs/xorq/pull/1753)
- Bump adbc-driver-gizmosql from >=1.1.3 to >=1.1.5 by @prmoore77 in [#1763](https://github.com/xorq-labs/xorq/pull/1763)
- Fuse catalog source wrappers for database backends by @hussainsultan in [#1761](https://github.com/xorq-labs/xorq/pull/1761)

#### Fixed
- Avoid wrapping Expr without backend by @mesejo in [#1731](https://github.com/xorq-labs/xorq/pull/1731)
- Make test_j_k_moves_cursor resilient to slow CI by @dlovell in [#1746](https://github.com/xorq-labs/xorq/pull/1746)
- Eliminate race in test_j_k_moves_cursor by @dlovell in [#1749](https://github.com/xorq-labs/xorq/pull/1749)
- Restore --pdb behavior for catalog commands by @dlovell in [#1762](https://github.com/xorq-labs/xorq/pull/1762)

## [0.3.16] - 2026-03-24
### Details
#### Added
- Add LazyBackend by @mesejo in [#1655](https://github.com/xorq-labs/xorq/pull/1655)
- Add ExprKind.Source to distinguish source from transformed expressions by @hussainsultan in [#1727](https://github.com/xorq-labs/xorq/pull/1727)
- Add catalog schema (XOR-241) by @mesejo in [#1686](https://github.com/xorq-labs/xorq/pull/1686)

#### Changed
- Expand ci-benchmark to cover all benchmark tests, drop codspeed by @mesejo in [#1724](https://github.com/xorq-labs/xorq/pull/1724)
- Normalize sequential IDs for deterministic build hashes by @dlovell in [#1728](https://github.com/xorq-labs/xorq/pull/1728)
- Use __func_name__ for UDF SQL names and extract canonicalize_expr by @dlovell in [#1735](https://github.com/xorq-labs/xorq/pull/1735)

#### Fixed
- Use typed cache to prevent int/bool collision in translate_from_yaml by @hussainsultan in [#1725](https://github.com/xorq-labs/xorq/pull/1725)
- Handle scalar expressions in _entry_info by @ghoersti in [#1726](https://github.com/xorq-labs/xorq/pull/1726)
- Normalize path kwarg in Read nodes for cross-backen… by @dlovell in [#1730](https://github.com/xorq-labs/xorq/pull/1730)
- Stabilize ScalarUDF normalization across processes by @dlovell in [#1738](https://github.com/xorq-labs/xorq/pull/1738)
- Stabilize inmemory read yaml by @dlovell in [#1739](https://github.com/xorq-labs/xorq/pull/1739)

## [0.3.15] - 2026-03-17
### Details
#### Added
- Add Expr kind (XOR-244) by @mesejo in [#1682](https://github.com/xorq-labs/xorq/pull/1682)

#### Changed
- Format with ruff by @mesejo in [#1704](https://github.com/xorq-labs/xorq/pull/1704)
- Bump virtualenv from 20.33.0 to 20.36.1 by @dependabot[bot] in [#1707](https://github.com/xorq-labs/xorq/pull/1707)
- Remappers by @dlovell in [#1708](https://github.com/xorq-labs/xorq/pull/1708)
- Update dependency black to v26 [security] by @renovate[bot] in [#1711](https://github.com/xorq-labs/xorq/pull/1711)
- Allow opting out of assert_consistency on Catalog init by @dlovell in [#1714](https://github.com/xorq-labs/xorq/pull/1714)
- Switch sdist format from tgz to zip by @dlovell in [#1716](https://github.com/xorq-labs/xorq/pull/1716)
- Switch catalog and download_utils from tgz to zip by @dlovell in [#1717](https://github.com/xorq-labs/xorq/pull/1717)

#### Fixed
- Resolve DeprecationWarning and FutureWarning in tests by @mesejo in [#1706](https://github.com/xorq-labs/xorq/pull/1706)
- Do not pass None values to span.add_event by @mesejo in [#1709](https://github.com/xorq-labs/xorq/pull/1709)

#### Removed
- Remove functools.cache from methods by @mesejo in [#1684](https://github.com/xorq-labs/xorq/pull/1684)
- Remove __main__ by @mesejo in [#1719](https://github.com/xorq-labs/xorq/pull/1719)

## [0.3.14] - 2026-03-09
### Details
#### Added
- Add HashingTag node for hash-contributing metadata tags by @hussainsultan in [#1681](https://github.com/xorq-labs/xorq/pull/1681)
- Add benchmark workflow with PR regression alerts by @mesejo in [#1694](https://github.com/xorq-labs/xorq/pull/1694)
- Add actionlint to pre-commit config by @mesejo in [#1699](https://github.com/xorq-labs/xorq/pull/1699)
- Add pipeline introspection via structured tag metadata by @dlovell in [#1691](https://github.com/xorq-labs/xorq/pull/1691)

#### Changed
- Defer OTLP exporter imports until first use by @dlovell in [#1690](https://github.com/xorq-labs/xorq/pull/1690)
- Convert test classes to standalone functions by @ghoersti in [#1667](https://github.com/xorq-labs/xorq/pull/1667)
- Update template commit hashes by @mesejo in [#1695](https://github.com/xorq-labs/xorq/pull/1695)

#### Fixed
- Defer import of xorq.ibis_yaml.translate by @dlovell in [#1689](https://github.com/xorq-labs/xorq/pull/1689)
- Ensure python3.10 compat by @dlovell in [#1693](https://github.com/xorq-labs/xorq/pull/1693)
- Cli no subcommand prints help by @dlovell in [#1696](https://github.com/xorq-labs/xorq/pull/1696)
- Race condition on tui refresh by @dlovell in [#1697](https://github.com/xorq-labs/xorq/pull/1697)

#### Removed
- Remove redundant handlers by @dlovell in [#1692](https://github.com/xorq-labs/xorq/pull/1692)

## [0.3.13] - 2026-03-06
### Details
#### Changed
- Persist structured run logs by @mesejo in [#1631](https://github.com/xorq-labs/xorq/pull/1631)
- Update deps, simplify DDL/DML execution, and enable OAuth/SSO by @prmoore77 in [#1659](https://github.com/xorq-labs/xorq/pull/1659)
- Enable PLC0415 to enforce module-level imports in tests by @dlovell in [#1677](https://github.com/xorq-labs/xorq/pull/1677)
- Update templates by @mesejo in [#1680](https://github.com/xorq-labs/xorq/pull/1680)
- Start only required docker services per backend job by @mesejo in [#1679](https://github.com/xorq-labs/xorq/pull/1679)
- Switch codspeed mode from instrumentation to simulation by @mesejo in [#1687](https://github.com/xorq-labs/xorq/pull/1687)

#### Fixed
- Handle `string(N)` length qualifier from Postgres `VARCHAR` columns by @gmurro in [#1668](https://github.com/xorq-labs/xorq/pull/1668)
- Correct do_into_backend conditions for struct and nested types by @dlovell in [#1675](https://github.com/xorq-labs/xorq/pull/1675)
- Allow Pipeline.fit without target for ClusterMixin predict step by @ghoersti in [#1676](https://github.com/xorq-labs/xorq/pull/1676)
- Deduplicate YAML output and simplify serialization by @mesejo in [#1671](https://github.com/xorq-labs/xorq/pull/1671)
- Benchmark catalog cli by @dlovell in [#1678](https://github.com/xorq-labs/xorq/pull/1678)
- Select fusion by @dlovell in [#1670](https://github.com/xorq-labs/xorq/pull/1670)
- Fix quadratic hashing regression in build_column_trees by @paddymul in [#1685](https://github.com/xorq-labs/xorq/pull/1685)

#### Removed
- Remove redundant import by @dlovell in [#1654](https://github.com/xorq-labs/xorq/pull/1654)

## New Contributors
* @gmurro made their first contribution in [#1668](https://github.com/xorq-labs/xorq/pull/1668)
## [0.3.12] - 2026-03-04
### Details
#### Added
- Add run-cached command by @hussainsultan in [#1613](https://github.com/xorq-labs/xorq/pull/1613)
- Add structured logging and telemetry to run_command by @mesejo in [#1615](https://github.com/xorq-labs/xorq/pull/1615)
- Add tui flag with Textual DataTable viewer by @hussainsultan in [#1611](https://github.com/xorq-labs/xorq/pull/1611)
- Add release-drafter workflow by @mesejo in [#1622](https://github.com/xorq-labs/xorq/pull/1622)
- Add translation for bytes by @dlovell in [#1625](https://github.com/xorq-labs/xorq/pull/1625)
- Add autolabeler for conventional commits by @mesejo in [#1634](https://github.com/xorq-labs/xorq/pull/1634)
- Add catalog list-aliases command by @dlovell in [#1633](https://github.com/xorq-labs/xorq/pull/1633)
- Add descriptive messages to assert statements by @hussainsultan in [#1639](https://github.com/xorq-labs/xorq/pull/1639)
- Add --alias and --name flags to xorq run by @hussainsultan in [#1638](https://github.com/xorq-labs/xorq/pull/1638)
- Add ruff B (flake8-bugbear) rules and fix violations by @mesejo in [#1658](https://github.com/xorq-labs/xorq/pull/1658)
- Add ruff C4 and FURB rules and fix violations by @mesejo in [#1664](https://github.com/xorq-labs/xorq/pull/1664)

#### Changed
- Enable parallel testing and add trino backend to matrix by @mesejo in [#1614](https://github.com/xorq-labs/xorq/pull/1614)
- Bump runner fix failing tests by @ghoersti in [#1629](https://github.com/xorq-labs/xorq/pull/1629)
- Update Catalog reference file name and package path by @mesejo in [#1630](https://github.com/xorq-labs/xorq/pull/1630)
- Update dependency filelock to v3.20.3 [security] by @renovate[bot] in [#1637](https://github.com/xorq-labs/xorq/pull/1637)
- Skip install test on pull requests by @mesejo in [#1641](https://github.com/xorq-labs/xorq/pull/1641)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.15.4 by @renovate[bot] in [#1645](https://github.com/xorq-labs/xorq/pull/1645)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.10.7 by @renovate[bot] in [#1646](https://github.com/xorq-labs/xorq/pull/1646)
- Update dependency ipykernel to <7.3.0,>=6.29.4 by @renovate[bot] in [#1647](https://github.com/xorq-labs/xorq/pull/1647)
- Update dependency ipython to <9.11.0,>=8.19.0 by @renovate[bot] in [#1648](https://github.com/xorq-labs/xorq/pull/1648)
- Update dependency pytest-codspeed to <4.3.1,>=3.0.0 by @renovate[bot] in [#1649](https://github.com/xorq-labs/xorq/pull/1649)
- Update dependency ruff to v0.15.4 by @renovate[bot] in [#1650](https://github.com/xorq-labs/xorq/pull/1650)
- Bump urllib3 from 2.5.0 to 2.6.3 by @dependabot[bot] in [#1656](https://github.com/xorq-labs/xorq/pull/1656)
- Update postgres docker tag to v17.9 by @renovate[bot] in [#1651](https://github.com/xorq-labs/xorq/pull/1651)
- Bump pyasn1 from 0.6.1 to 0.6.2 by @dependabot[bot] in [#1657](https://github.com/xorq-labs/xorq/pull/1657)
- Bump nbconvert from 7.16.6 to 7.17.0 by @dependabot[bot] in [#1661](https://github.com/xorq-labs/xorq/pull/1661)
- Bump aiohttp from 3.12.15 to 3.13.3 by @dependabot[bot] in [#1662](https://github.com/xorq-labs/xorq/pull/1662)
- Bump python-multipart from 0.0.20 to 0.0.22 by @dependabot[bot] in [#1663](https://github.com/xorq-labs/xorq/pull/1663)
- Bump protobuf from 6.31.1 to 6.33.5 by @dependabot[bot] in [#1665](https://github.com/xorq-labs/xorq/pull/1665)
- Bump starlette from 0.47.2 to 0.49.1 by @dependabot[bot] in [#1666](https://github.com/xorq-labs/xorq/pull/1666)

#### Fixed
- Eliminate exponential traversal in _build_column_tree by @paddymul in [#1619](https://github.com/xorq-labs/xorq/pull/1619)
- Deferred read hash collision by @dlovell in [#1621](https://github.com/xorq-labs/xorq/pull/1621)
- Round float values to 2 decimals in data preview by @hussainsultan in [#1632](https://github.com/xorq-labs/xorq/pull/1632)
- Update dependency fsspec to >=2024.6.1,<2025.12.1 by @renovate[bot] in [#1653](https://github.com/xorq-labs/xorq/pull/1653)
- Memtable equals by @dlovell in [#1644](https://github.com/xorq-labs/xorq/pull/1644)
- Avoid eager model execution in score_expr and Scorer.from_spec by @ghoersti in [#1660](https://github.com/xorq-labs/xorq/pull/1660)

#### Removed
- Remove duplicate run_cached_command definition by @mesejo in [#1624](https://github.com/xorq-labs/xorq/pull/1624)
- Remove slow-level-1 for py3.10 by @mesejo in [#1635](https://github.com/xorq-labs/xorq/pull/1635)

## [0.3.11] - 2026-02-24
### Details
#### Added
- Add GizmoSQL backend (DuckDB over Arrow Flight SQL) by @prmoore77 in [#1586](https://github.com/xorq-labs/xorq/pull/1586)
- Add caching classes by @dlovell in [#1594](https://github.com/xorq-labs/xorq/pull/1594)
- Add memoization to gen_downstream to prevent exponential traversals by @hussainsultan in [#1515](https://github.com/xorq-labs/xorq/pull/1515)
- Add new catalog by @dlovell in [#1597](https://github.com/xorq-labs/xorq/pull/1597)
- Add substantive messages to bare exception raises by @dlovell in [#1606](https://github.com/xorq-labs/xorq/pull/1606)
- Add aliases by @dlovell in [#1608](https://github.com/xorq-labs/xorq/pull/1608)

#### Changed
- Convert from argparse to click by @dlovell in [#1596](https://github.com/xorq-labs/xorq/pull/1596)
- Update dependency uv to v0.9.6 [security] by @renovate[bot] in [#1543](https://github.com/xorq-labs/xorq/pull/1543)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.15.2 by @renovate[bot] in [#1549](https://github.com/xorq-labs/xorq/pull/1549)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.10.4 by @renovate[bot] in [#1550](https://github.com/xorq-labs/xorq/pull/1550)
- Update dependency mcp to v1.23.0 [security] by @renovate[bot] in [#1544](https://github.com/xorq-labs/xorq/pull/1544)
- Update dependency pip to v26 [security] by @renovate[bot] in [#1545](https://github.com/xorq-labs/xorq/pull/1545)
- Update dependency cryptography to v46 [security] by @renovate[bot] in [#1573](https://github.com/xorq-labs/xorq/pull/1573)
- Aliases by @dlovell in [#1612](https://github.com/xorq-labs/xorq/pull/1612)
- Update dependency black to v25.12.0 by @renovate[bot] in [#1551](https://github.com/xorq-labs/xorq/pull/1551)
- Update dependency coverage to v7.13.4 by @renovate[bot] in [#1552](https://github.com/xorq-labs/xorq/pull/1552)

#### Fixed
- Correct unbound node replacement by @dlovell in [#1591](https://github.com/xorq-labs/xorq/pull/1591)
- Drain both pipes concurrently to prevent deadlock by @dlovell in [#1601](https://github.com/xorq-labs/xorq/pull/1601)
- Require python < 3.14 because of pyarrow issue by @dlovell in [#1602](https://github.com/xorq-labs/xorq/pull/1602)
- Fix exponential build_expr scaling for deep FittedPipeline expressions by @dlovell in [#1604](https://github.com/xorq-labs/xorq/pull/1604)
- Update docs to reflect current code by @mesejo in [#1607](https://github.com/xorq-labs/xorq/pull/1607)
- Uv_tool_run: enable setting python version by @dlovell in [#1603](https://github.com/xorq-labs/xorq/pull/1603)
- Use datafusion<52.0.0 for ibis compatibility tests by @mesejo in [#1609](https://github.com/xorq-labs/xorq/pull/1609)
- Update templates hash by @mesejo in [#1610](https://github.com/xorq-labs/xorq/pull/1610)

#### Removed
- Remove rich from lineage_utils by @hussainsultan in [#1595](https://github.com/xorq-labs/xorq/pull/1595)
- Remove xfail by @mesejo in [#1616](https://github.com/xorq-labs/xorq/pull/1616)

## New Contributors
* @prmoore77 made their first contribution in [#1586](https://github.com/xorq-labs/xorq/pull/1586)
## [0.3.10] - 2026-02-18
### Details
#### Added
- Add YAML serialization for DateUnit, TimeUnit, and TimestampUnit… by @hussainsultan in [#1577](https://github.com/xorq-labs/xorq/pull/1577)
- Add YAML serialization for ParquetTTLSnapshotCache and SourceSn… by @hussainsultan in [#1578](https://github.com/xorq-labs/xorq/pull/1578)
- Add xorq.ibis_yaml.{build_expr,load_expr} by @dlovell in [#1574](https://github.com/xorq-labs/xorq/pull/1574)
- Add attr_utils.{convert_sorted_kwargs_tuple,validate_kwargs_tuple} by @dlovell in [#1585](https://github.com/xorq-labs/xorq/pull/1585)

#### Changed
- Sklearn-non-scorer-metrics by @ghoersti in [#1576](https://github.com/xorq-labs/xorq/pull/1576)

#### Fixed
- Sanitize read names by @dlovell in [#1581](https://github.com/xorq-labs/xorq/pull/1581)
- Relocatable builds by @dlovell in [#1582](https://github.com/xorq-labs/xorq/pull/1582)
- Cache hash collision by @hussainsultan in [#1587](https://github.com/xorq-labs/xorq/pull/1587)

## [0.3.9] - 2026-02-10
### Details
#### Changed
- Sklearn scorers by @ghoersti in [#1565](https://github.com/xorq-labs/xorq/pull/1565)

#### Fixed
- Fixed the link to the quickstart in the README by @paddymul in [#1559](https://github.com/xorq-labs/xorq/pull/1559)

## New Contributors
* @paddymul made their first contribution in [#1564](https://github.com/xorq-labs/xorq/pull/1564)

## [0.3.8] - 2026-02-06
### Details
#### Added
- Add grpc otel exporter by @hussainsultan in [#1488](https://github.com/xorq-labs/xorq/pull/1488)

#### Changed
- Serve-unbound to accept snapshot hash by @hussainsultan in [#1478](https://github.com/xorq-labs/xorq/pull/1478)
- Update DuckDB backend code by @mesejo in [#1351](https://github.com/xorq-labs/xorq/pull/1351)
- Update README and add architecture/intro SVG diagrams by @hussainsultan in [#1473](https://github.com/xorq-labs/xorq/pull/1473)
- Sklearn metrics by @dlovell in [#1514](https://github.com/xorq-labs/xorq/pull/1514)
- Run-unbound: enable passing file/stream to read from by @dlovell in [#1525](https://github.com/xorq-labs/xorq/pull/1525)
- Adjust hero heading size and text wrapping by @Olamideod in [#1530](https://github.com/xorq-labs/xorq/pull/1530)
- Restructure the reference documentation and add a glossary by @Olamideod in [#1538](https://github.com/xorq-labs/xorq/pull/1538)
- Consolidate get_structer_out and clarify KV-encoding proper… by @ghoersti in [#1541](https://github.com/xorq-labs/xorq/pull/1541)

#### Fixed
- Update quickstart.qmd with valid udxf client by @mesejo in [#1503](https://github.com/xorq-labs/xorq/pull/1503)
- Specify the type of the output format (OutputFormats) by @mesejo in [#1504](https://github.com/xorq-labs/xorq/pull/1504)
- Properly detect memtables on load by @dlovell in [#1520](https://github.com/xorq-labs/xorq/pull/1520)
- Fix UI styling and fonts by @Olamideod in [#1512](https://github.com/xorq-labs/xorq/pull/1512)
- ExprLoader.deferred_read_to_memtables: return an op by @dlovell in [#1524](https://github.com/xorq-labs/xorq/pull/1524)
- Deal with possible exprs in expr scalar udf by @dlovell in [#1527](https://github.com/xorq-labs/xorq/pull/1527)
- Require sqlglot <28.7.0 by @dlovell in [#1542](https://github.com/xorq-labs/xorq/pull/1542)
- Connection equivalence by @dlovell in [#1556](https://github.com/xorq-labs/xorq/pull/1556)
- Restore ibis Expr._find_backend by @dlovell in [#1557](https://github.com/xorq-labs/xorq/pull/1557)

#### Removed
- Remove from fitted steps, register : OneHotEncoder, TfIdfVector… by @ghoersti in [#1531](https://github.com/xorq-labs/xorq/pull/1531)

## [0.3.7] - 2026-01-08
### Details
#### Added
- Add sdist.tar.gz as part of build artifacts by @hussainsultan in [#1477](https://github.com/xorq-labs/xorq/pull/1477)

#### Changed
- Restructure documentation and populate the Getting Started and Tutorials tabs by @Olamideod in [#1451](https://github.com/xorq-labs/xorq/pull/1451)
- Refactor expr dump/load, naming by @dlovell in [#1492](https://github.com/xorq-labs/xorq/pull/1492)
- Cleanup translate by @mesejo in [#1459](https://github.com/xorq-labs/xorq/pull/1459)

#### Removed
- Remove assert_not_in_nix_shell for uv_tool_run by @hussainsultan in [#1494](https://github.com/xorq-labs/xorq/pull/1494)

## [0.3.6] - 2026-01-05
### Details
#### Added
- Add new embedded backend ops by @mesejo in [#1464](https://github.com/xorq-labs/xorq/pull/1464)
- Add cases by @mesejo in [#1480](https://github.com/xorq-labs/xorq/pull/1480)
- Add BinaryView type by @hussainsultan in [#1481](https://github.com/xorq-labs/xorq/pull/1481)

#### Changed
- Use snapshot hash and node refs by @dlovell in [#1462](https://github.com/xorq-labs/xorq/pull/1462)
- Update hexdigest by @mesejo
- Dtype dedup by @dlovell in [#1469](https://github.com/xorq-labs/xorq/pull/1469)
- Init_templates.py by @dlovell in [#1476](https://github.com/xorq-labs/xorq/pull/1476)
- Arrow ipc pipe by @dlovell in [#1479](https://github.com/xorq-labs/xorq/pull/1479)
- Update dependency pytest to v9.0.2 by @renovate[bot] in [#1485](https://github.com/xorq-labs/xorq/pull/1485)
- Update actions/create-github-app-token action to v2.2.1 by @renovate[bot] in [#1482](https://github.com/xorq-labs/xorq/pull/1482)
- Update codecov/codecov-action action to v5.5.2 by @renovate[bot] in [#1483](https://github.com/xorq-labs/xorq/pull/1483)
- Update dependency pre-commit to v4.5.1 by @renovate[bot] in [#1484](https://github.com/xorq-labs/xorq/pull/1484)
- Update ruff to 0.14.10 by @mesejo in [#1489](https://github.com/xorq-labs/xorq/pull/1489)
- Use datafusion default strftime by @mesejo in [#1472](https://github.com/xorq-labs/xorq/pull/1472)

#### Fixed
- Update snapshot by @dlovell in [#1475](https://github.com/xorq-labs/xorq/pull/1475)
- Enforce order_by arg to first and last in mutate by @mesejo in [#1470](https://github.com/xorq-labs/xorq/pull/1470)

## [0.3.5] - 2025-12-22
### Details
#### Added
- Add Working with the documentation section by @mesejo in [#1392](https://github.com/xorq-labs/xorq/pull/1392)
- Added windows installation across tutorials by @Olamideod in [#1402](https://github.com/xorq-labs/xorq/pull/1402)
- Added an official style guide by @Olamideod in [#1403](https://github.com/xorq-labs/xorq/pull/1403)
- Add Vale linter configuration files by @Olamideod in [#1408](https://github.com/xorq-labs/xorq/pull/1408)
- Add temporal delta ops compiling by @mesejo in [#1399](https://github.com/xorq-labs/xorq/pull/1399)
- Added vale linter integration guide to the repo by @Olamideod in [#1410](https://github.com/xorq-labs/xorq/pull/1410)
- Add FillNull and NullIf translations by @mesejo in [#1437](https://github.com/xorq-labs/xorq/pull/1437)
- Add missing ops by @mesejo in [#1441](https://github.com/xorq-labs/xorq/pull/1441)
- Add TableUnnest op by @mesejo in [#1436](https://github.com/xorq-labs/xorq/pull/1436)
- Add ParquetSnapshotStorage by @hussainsultan in [#1449](https://github.com/xorq-labs/xorq/pull/1449)

#### Changed
- Reference the Style Guide in CONTRIBUTING.m by @Olamideod in [#1405](https://github.com/xorq-labs/xorq/pull/1405)
- Update README by @hussainsultan in [#1286](https://github.com/xorq-labs/xorq/pull/1286)
- Update dependency blackdoc to v0.4.6 by @renovate[bot] in [#1421](https://github.com/xorq-labs/xorq/pull/1421)
- Update dependency ruff to v0.14.7 by @renovate[bot] in [#1422](https://github.com/xorq-labs/xorq/pull/1422)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.14.7 by @renovate[bot] in [#1423](https://github.com/xorq-labs/xorq/pull/1423)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.9.13 by @renovate[bot] in [#1424](https://github.com/xorq-labs/xorq/pull/1424)
- Update actions/create-github-app-token action to v2.2.0 by @renovate[bot] in [#1425](https://github.com/xorq-labs/xorq/pull/1425)
- Update dependency black to v25.11.0 by @renovate[bot] in [#1426](https://github.com/xorq-labs/xorq/pull/1426)
- Update dependency coverage to v7.12.0 by @renovate[bot] in [#1427](https://github.com/xorq-labs/xorq/pull/1427)
- Update dependency ipython to <9.8.0,>=8.19.0 by @renovate[bot] in [#1428](https://github.com/xorq-labs/xorq/pull/1428)
- Update dependency pre-commit to v4.5.0 by @renovate[bot] in [#1429](https://github.com/xorq-labs/xorq/pull/1429)
- Update actions/checkout action to v6 by @renovate[bot] in [#1432](https://github.com/xorq-labs/xorq/pull/1432)
- Apply sentence case per style guide by @Olamideod in [#1420](https://github.com/xorq-labs/xorq/pull/1420)
- Update postgres docker tag to v17.7 by @renovate[bot] in [#1430](https://github.com/xorq-labs/xorq/pull/1430)
- Update astral-sh/setup-uv action to v7 by @renovate[bot] in [#1433](https://github.com/xorq-labs/xorq/pull/1433)
- Update dependency ipykernel to v7 by @renovate[bot] in [#1434](https://github.com/xorq-labs/xorq/pull/1434)
- Update dependency pytest to v9 by @renovate[bot] in [#1435](https://github.com/xorq-labs/xorq/pull/1435)
- Make walk nodes deterministic by @mesejo in [#1453](https://github.com/xorq-labs/xorq/pull/1453)
- Parquet ttl cache by @dlovell in [#1455](https://github.com/xorq-labs/xorq/pull/1455)
- Simplify translate by @mesejo in [#1457](https://github.com/xorq-labs/xorq/pull/1457)
- Translation context methods by @dlovell in [#1460](https://github.com/xorq-labs/xorq/pull/1460)
- Rename let to xorq by @mesejo in [#1450](https://github.com/xorq-labs/xorq/pull/1450)
- Update hexdigest snapshot by @mesejo in [#1466](https://github.com/xorq-labs/xorq/pull/1466)

#### Fixed
- Asof_join with different column names by @mesejo in [#1414](https://github.com/xorq-labs/xorq/pull/1414)
- Update dependency fsspec to >=2024.6.1,<2025.10.1 by @renovate[bot] in [#1431](https://github.com/xorq-labs/xorq/pull/1431)
- Example with named memtable by @mesejo in [#1458](https://github.com/xorq-labs/xorq/pull/1458)
- Patch normalize token retain lazy by @dlovell in [#1461](https://github.com/xorq-labs/xorq/pull/1461)
- SdistBuilder: use untgzed dir as --with arg to uv by @dlovell in [#1465](https://github.com/xorq-labs/xorq/pull/1465)
- Update caching examples by @mesejo in [#1463](https://github.com/xorq-labs/xorq/pull/1463)

#### Removed
- Remove unused ls command by @mesejo in [#1394](https://github.com/xorq-labs/xorq/pull/1394)

## New Contributors
* @Olamideod made their first contribution in [#1420](https://github.com/xorq-labs/xorq/pull/1420)
## [0.3.4] - 2025-11-19
### Details
#### Added
- Add strftime function by @mesejo in [#1373](https://github.com/xorq-labs/xorq/pull/1373)
- Add find_in_set by @mesejo in [#1375](https://github.com/xorq-labs/xorq/pull/1375)
- Add help for uv-build and uv-run commands by @mesejo in [#1395](https://github.com/xorq-labs/xorq/pull/1395)

#### Changed
- Correct installation of quickstart by @mesejo in [#1379](https://github.com/xorq-labs/xorq/pull/1379)
- Automate preview by @mesejo in [#1380](https://github.com/xorq-labs/xorq/pull/1380)
- Rollback automatic preview of docs by @mesejo in [#1383](https://github.com/xorq-labs/xorq/pull/1383)
- Use xorq[examples] across tutorials by @mesejo in [#1388](https://github.com/xorq-labs/xorq/pull/1388)
- Use pyscopg[binary] by @mesejo in [#1396](https://github.com/xorq-labs/xorq/pull/1396)

#### Fixed
- Fix FrozenDict replacement by @mesejo in [#1385](https://github.com/xorq-labs/xorq/pull/1385)

#### Removed
- Remove requirements-dev.txt by @mesejo in [#1387](https://github.com/xorq-labs/xorq/pull/1387)

## [0.3.3] - 2025-11-11
### Details
#### Added
- Add builtin containers in from_ibis by @mesejo in [#1369](https://github.com/xorq-labs/xorq/pull/1369)
- Add hexdigest function by @mesejo in [#1374](https://github.com/xorq-labs/xorq/pull/1374)
- Support version >= 1.4.1 by @mesejo in [#1377](https://github.com/xorq-labs/xorq/pull/1377)

#### Changed
- Enable lock file maintenance in renovatebot by @mesejo in [#1370](https://github.com/xorq-labs/xorq/pull/1370)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.9.7 by @renovate[bot] in [#1367](https://github.com/xorq-labs/xorq/pull/1367)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.14.3 by @renovate[bot] in [#1366](https://github.com/xorq-labs/xorq/pull/1366)
- Update postgres docker tag to v17.6 by @renovate[bot] in [#1365](https://github.com/xorq-labs/xorq/pull/1365)
- Disable setup-python dependency updates by @mesejo in [#1371](https://github.com/xorq-labs/xorq/pull/1371)
- Update dependency trino to v0.336.0 by @renovate[bot] in [#1364](https://github.com/xorq-labs/xorq/pull/1364)
- Update dependencies pytest-codspeed, coverage, blackdoc by @renovate[bot] in [#1361](https://github.com/xorq-labs/xorq/pull/1361)
- Update dependency ruff to v0.14.3 by @renovate[bot] in [#1363](https://github.com/xorq-labs/xorq/pull/1363)
- Move expr_to_unbound by @mesejo in [#1357](https://github.com/xorq-labs/xorq/pull/1357)

## [0.3.2] - 2025-11-03
### Details
#### Added
- Add Multiply and Hash ops by @mesejo in [#1183](https://github.com/xorq-labs/xorq/pull/1183)
- Add `storage` arg to `Pipeline.fit` by @dlovell in [#1257](https://github.com/xorq-labs/xorq/pull/1257)
- Add better error message for ValueError by @mesejo in [#1263](https://github.com/xorq-labs/xorq/pull/1263)
- Add reduction ops by @mesejo in [#1265](https://github.com/xorq-labs/xorq/pull/1265)
- Add xorq-psql by @dlovell in [#1270](https://github.com/xorq-labs/xorq/pull/1270)
- Add valid default xorq.expr.udf.agg.pandas_df name by @mesejo in [#1278](https://github.com/xorq-labs/xorq/pull/1278)
- Add sklearn_classifier_comparison by @dlovell in [#1273](https://github.com/xorq-labs/xorq/pull/1273)
- Add sqlite backend by @mesejo in [#1244](https://github.com/xorq-labs/xorq/pull/1244)
- Add pandas tests by @mesejo in [#1295](https://github.com/xorq-labs/xorq/pull/1295)
- Add tagging for ml ops by @mesejo in [#1297](https://github.com/xorq-labs/xorq/pull/1297)
- Add keypair auth by @dlovell in [#1334](https://github.com/xorq-labs/xorq/pull/1334)
- Add benchmark for import by @mesejo in [#1342](https://github.com/xorq-labs/xorq/pull/1342)
- Add sops by @dlovell in [#1337](https://github.com/xorq-labs/xorq/pull/1337)
- Add default database/schema from env vars by @dlovell in [#1353](https://github.com/xorq-labs/xorq/pull/1353)
- Add from_ibis function by @mesejo in [#1354](https://github.com/xorq-labs/xorq/pull/1354)

#### Changed
- Test weather_lib example by @mesejo in [#1254](https://github.com/xorq-labs/xorq/pull/1254)
- Easily uncache by @dlovell in [#1256](https://github.com/xorq-labs/xorq/pull/1256)
- Improve no-extra runner by @mesejo in [#1231](https://github.com/xorq-labs/xorq/pull/1231)
- Add translation for First and Any ops by @mesejo in [#1264](https://github.com/xorq-labs/xorq/pull/1264)
- Better metadata by @dlovell in [#1271](https://github.com/xorq-labs/xorq/pull/1271)
- Split slow test workflow by @mesejo in [#1272](https://github.com/xorq-labs/xorq/pull/1272)
- Train test split default by @dlovell in [#1196](https://github.com/xorq-labs/xorq/pull/1196)
- Update readme with bottoms-up messaging by @hussainsultan in [#1280](https://github.com/xorq-labs/xorq/pull/1280)
- Update xorq_datafusion version by @mesejo in [#1284](https://github.com/xorq-labs/xorq/pull/1284)
- Move tests to the dedicated package by @mesejo in [#1293](https://github.com/xorq-labs/xorq/pull/1293)
- Move pandas backend out of vendored ibis by @mesejo in [#1296](https://github.com/xorq-labs/xorq/pull/1296)
- Allow for specifying compiler in to_sql by @mesejo in [#1283](https://github.com/xorq-labs/xorq/pull/1283)
- Improve testing by @mesejo in [#1287](https://github.com/xorq-labs/xorq/pull/1287)
- Update quickstart.qmd by @mesejo in [#1299](https://github.com/xorq-labs/xorq/pull/1299)
- Update quarto version by @mesejo in [#1315](https://github.com/xorq-labs/xorq/pull/1315)
- Chore: use Cloudfare CDN polyfill version by @mesejo in [#1314](https://github.com/xorq-labs/xorq/pull/1314)
- Change Bitnami Catalog (docker images) by @mesejo in [#1316](https://github.com/xorq-labs/xorq/pull/1316)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.8.22 by @renovate[bot] in [#1320](https://github.com/xorq-labs/xorq/pull/1320)
- Update dependency blackdoc to v0.4.3 by @renovate[bot] in [#1317](https://github.com/xorq-labs/xorq/pull/1317)
- Update dependency coverage to v7.10.7 by @renovate[bot] in [#1318](https://github.com/xorq-labs/xorq/pull/1318)
- Update dependency pytest to v8.4.2 by @renovate[bot] in [#1319](https://github.com/xorq-labs/xorq/pull/1319)
- Update actions/create-github-app-token action to v2.1.4 by @renovate[bot] in [#1321](https://github.com/xorq-labs/xorq/pull/1321)
- Update codecov/codecov-action action to v5.5.1 by @renovate[bot] in [#1322](https://github.com/xorq-labs/xorq/pull/1322)
- Update dependency black to v25.9.0 by @renovate[bot] in [#1323](https://github.com/xorq-labs/xorq/pull/1323)
- Update dependency ipython to <9.7.0,>=8.19.0 by @renovate[bot] in [#1324](https://github.com/xorq-labs/xorq/pull/1324)
- Update dependency pre-commit to v4.3.0 by @renovate[bot] in [#1325](https://github.com/xorq-labs/xorq/pull/1325)
- Update dependency pytest-cov to v6.3.0 by @renovate[bot] in [#1326](https://github.com/xorq-labs/xorq/pull/1326)
- Make CachedNode inherit DatabaseTable by @mesejo in [#1307](https://github.com/xorq-labs/xorq/pull/1307)
- Ensure expr is indeed an ibis Expr by @mesejo in [#1328](https://github.com/xorq-labs/xorq/pull/1328)
- Update postgres Backend to latest ibis code by @mesejo in [#1329](https://github.com/xorq-labs/xorq/pull/1329)
- Make Read inherit from DatabaseTable by @mesejo in [#1309](https://github.com/xorq-labs/xorq/pull/1309)
- Add ValueError messages by @ryanping in [#1330](https://github.com/xorq-labs/xorq/pull/1330)
- Use evolve instead of defining clone by @mesejo in [#1335](https://github.com/xorq-labs/xorq/pull/1335)
- Update snowflake Backend code by @mesejo in [#1343](https://github.com/xorq-labs/xorq/pull/1343)
- Create common ancestor for custom ops by @mesejo in [#1338](https://github.com/xorq-labs/xorq/pull/1338)
- Apply security updates described by dependabot by @mesejo in [#1356](https://github.com/xorq-labs/xorq/pull/1356)
- RemoteTable registration by @mesejo in [#1355](https://github.com/xorq-labs/xorq/pull/1355)

#### Fixed
- Timeout peek port by @dlovell in [#1255](https://github.com/xorq-labs/xorq/pull/1255)
- Skip re.search on Path object in _maybe_glob_pattern by @mesejo in [#1261](https://github.com/xorq-labs/xorq/pull/1261)
- Uncached fittedstep model by @dlovell in [#1260](https://github.com/xorq-labs/xorq/pull/1260)
- Use pytest importorskip to sklearn test by @mesejo in [#1262](https://github.com/xorq-labs/xorq/pull/1262)
- _ParquetStorage._put: write to a tmp location by @dlovell in [#1268](https://github.com/xorq-labs/xorq/pull/1268)
- _transform_deferred_reads: squelch warning re Path by @dlovell in [#1275](https://github.com/xorq-labs/xorq/pull/1275)
- Faster do_explode_encode by @dlovell in [#1269](https://github.com/xorq-labs/xorq/pull/1269)
- Pipeline infer features by @dlovell in [#1274](https://github.com/xorq-labs/xorq/pull/1274)
- Not execute doc code by @mesejo in [#1281](https://github.com/xorq-labs/xorq/pull/1281)
- Enable count by @dlovell in [#1290](https://github.com/xorq-labs/xorq/pull/1290)
- Train test splits pandas by @dlovell in [#1291](https://github.com/xorq-labs/xorq/pull/1291)
- Custom_hash for nameless Series by @mesejo in [#1289](https://github.com/xorq-labs/xorq/pull/1289)
- Distinct: register from_yaml loader by @dlovell in [#1303](https://github.com/xorq-labs/xorq/pull/1303)
- Fixup template tests by @dlovell in [#1311](https://github.com/xorq-labs/xorq/pull/1311)
- Fixup pipeline tagging tests by @dlovell in [#1312](https://github.com/xorq-labs/xorq/pull/1312)
- Default env var reference by @dlovell in [#1310](https://github.com/xorq-labs/xorq/pull/1310)
- Mermaid diagrams in vignettes by @mesejo in [#1327](https://github.com/xorq-labs/xorq/pull/1327)
- Residual fixups for psycopg update by @dlovell in [#1333](https://github.com/xorq-labs/xorq/pull/1333)
- Parse multiline env vars by @dlovell in [#1331](https://github.com/xorq-labs/xorq/pull/1331)
- Fix `UnboundLocalError` on connect by @dlovell in [#1341](https://github.com/xorq-labs/xorq/pull/1341)
- Snowflake GitHub Action by @mesejo in [#1344](https://github.com/xorq-labs/xorq/pull/1344)
- Create table from expr by @dlovell in [#1347](https://github.com/xorq-labs/xorq/pull/1347)
- Default create_object_udfs to False by @dlovell in [#1352](https://github.com/xorq-labs/xorq/pull/1352)

#### Removed
- Remove vendored ibis conftest.py by @mesejo in [#1300](https://github.com/xorq-labs/xorq/pull/1300)
- Remove commented code by @mesejo in [#1313](https://github.com/xorq-labs/xorq/pull/1313)
- Remove redundant normalization by @mesejo in [#1336](https://github.com/xorq-labs/xorq/pull/1336)
- Remove replace_cache_table by @mesejo in [#1348](https://github.com/xorq-labs/xorq/pull/1348)
- Remove legacy_replace_cache_table by @mesejo in [#1349](https://github.com/xorq-labs/xorq/pull/1349)

## New Contributors
* @ryanping made their first contribution in [#1330](https://github.com/xorq-labs/xorq/pull/1330)
## [0.3.1] - 2025-08-30
### Details
#### Added
- Add xorq app by @hussainsultan in [#1163](https://github.com/xorq-labs/xorq/pull/1163)
- Add CLI section in 10_minutes by @mesejo in [#1158](https://github.com/xorq-labs/xorq/pull/1158)
- Add Tag(Node) class, Expr.tag method by @dlovell in [#1205](https://github.com/xorq-labs/xorq/pull/1205)
- Add limit option to run by @hussainsultan in [#1203](https://github.com/xorq-labs/xorq/pull/1203)
- Support group by alias in aggregate by @hussainsultan in [#1224](https://github.com/xorq-labs/xorq/pull/1224)
- Add runner per backend by @mesejo in [#1210](https://github.com/xorq-labs/xorq/pull/1210)
- LETSQLAccessor: add property `tokenized` by @dlovell in [#1238](https://github.com/xorq-labs/xorq/pull/1238)
- Add listing and fetching of UnboundExprExchanger by @mesejo in [#1207](https://github.com/xorq-labs/xorq/pull/1207)
- Add catalog by @dlovell in [#1249](https://github.com/xorq-labs/xorq/pull/1249)

#### Changed
- Make xorq cli app to use all deps by @hussainsultan in [#1164](https://github.com/xorq-labs/xorq/pull/1164)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.12.7 by @renovate[bot] in [#1168](https://github.com/xorq-labs/xorq/pull/1168)
- Update dependency ruff to v0.12.7 by @renovate[bot] in [#1167](https://github.com/xorq-labs/xorq/pull/1167)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.8.4 by @renovate[bot] in [#1171](https://github.com/xorq-labs/xorq/pull/1171)
- Update bitnami/minio docker tag to v2025.7.23 by @renovate[bot] in [#1169](https://github.com/xorq-labs/xorq/pull/1169)
- Properly configure pin setup-python by @mesejo in [#1177](https://github.com/xorq-labs/xorq/pull/1177)
- Update dependency coverage to v7.10.2 by @renovate[bot] in [#1170](https://github.com/xorq-labs/xorq/pull/1170)
- Update dependency pytest-codspeed to v4 by @renovate[bot] in [#1173](https://github.com/xorq-labs/xorq/pull/1173)
- Make deferred read and sql outputs optional in BuildManager by @hussainsultan in [#1199](https://github.com/xorq-labs/xorq/pull/1199)
- Improve speed of ibis_yaml package by @mesejo in [#1202](https://github.com/xorq-labs/xorq/pull/1202)
- Move into_backend tests to test_into_backend.py by @mesejo in [#1178](https://github.com/xorq-labs/xorq/pull/1178)
- Bank marketing uses pipeline lib by @dlovell in [#1204](https://github.com/xorq-labs/xorq/pull/1204)
- Use local files for reducing execution time by @mesejo in [#1206](https://github.com/xorq-labs/xorq/pull/1206)
- Delay sklearn import by @dlovell in [#1215](https://github.com/xorq-labs/xorq/pull/1215)
- Delay pandas import by @dlovell in [#1219](https://github.com/xorq-labs/xorq/pull/1219)
- Use peek_port in test_serve_command by @mesejo in [#1221](https://github.com/xorq-labs/xorq/pull/1221)
- Reduce combinations and outdated workflows by @mesejo in [#1230](https://github.com/xorq-labs/xorq/pull/1230)
- Update penguins hexdigest by @mesejo in [#1236](https://github.com/xorq-labs/xorq/pull/1236)
- Move from xorq to xorq.api by @mesejo in [#1222](https://github.com/xorq-labs/xorq/pull/1222)
- Warn when a Read op targets a local file by @mesejo in [#1195](https://github.com/xorq-labs/xorq/pull/1195)
- Update project urls by @mesejo in [#1248](https://github.com/xorq-labs/xorq/pull/1248)
- Update CLI references with new commands by @sanajitjana in [#1245](https://github.com/xorq-labs/xorq/pull/1245)
- Disable weather_flight example temporarily by @mesejo in [#1251](https://github.com/xorq-labs/xorq/pull/1251)
- Update google-site-verification by @mesejo in [#1253](https://github.com/xorq-labs/xorq/pull/1253)

#### Fixed
- Update dependency datafusion to v48 by @renovate[bot] in [#1174](https://github.com/xorq-labs/xorq/pull/1174)
- Update dependency fsspec to >=2024.6.1,<2025.7.1 by @renovate[bot] in [#1172](https://github.com/xorq-labs/xorq/pull/1172)
- Update dependency pyarrow to v21 by @renovate[bot] in [#1175](https://github.com/xorq-labs/xorq/pull/1175)
- Ensure preserve_index=False in RecordBatch.from_pandas by @mesejo in [#1160](https://github.com/xorq-labs/xorq/pull/1160)
- Xorq serve inference by @dlovell in [#1176](https://github.com/xorq-labs/xorq/pull/1176)
- Fix riscv issuee in nix run by @hussainsultan in [#1185](https://github.com/xorq-labs/xorq/pull/1185)
- Fix pyarrow 21.0.0 build on darwin by @hussainsultan in [#1192](https://github.com/xorq-labs/xorq/pull/1192)
- Read_record_batches schema mismatch by @mesejo in [#1190](https://github.com/xorq-labs/xorq/pull/1190)
- Pointing to main of xorq-weather-lib by @mesejo in [#1188](https://github.com/xorq-labs/xorq/pull/1188)
- Register with table_name default value by @mesejo in [#1182](https://github.com/xorq-labs/xorq/pull/1182)
- Update flake inputs by @dlovell in [#1191](https://github.com/xorq-labs/xorq/pull/1191)
- .sql on deferred_read_* nodes by @mesejo in [#1184](https://github.com/xorq-labs/xorq/pull/1184)
- Rename serve cmd by @hussainsultan in [#1200](https://github.com/xorq-labs/xorq/pull/1200)
- Better serve-unbound con detection by @dlovell in [#1212](https://github.com/xorq-labs/xorq/pull/1212)
- Wrong arg limit in serve_unbound_parser by @mesejo in [#1226](https://github.com/xorq-labs/xorq/pull/1226)
- Use item accessor (square brackets) for tag column by @mesejo in [#1227](https://github.com/xorq-labs/xorq/pull/1227)
- Fix readme broken links by @hussainsultan in [#1234](https://github.com/xorq-labs/xorq/pull/1234)
- SourceStorage._put: don't pull local by @dlovell in [#1235](https://github.com/xorq-labs/xorq/pull/1235)
- Update reference by @mesejo in [#1243](https://github.com/xorq-labs/xorq/pull/1243)
- Allow None for the con in deferred_read_parquet by @mesejo
- Fix CLI command docs reference by @mesejo in [#1250](https://github.com/xorq-labs/xorq/pull/1250)
- Replace computed kwargs expr by @dlovell in [#1247](https://github.com/xorq-labs/xorq/pull/1247)

#### Removed
- Remove spurious riscv64 entry by @dlovell in [#1165](https://github.com/xorq-labs/xorq/pull/1165)
- Remove bind value in FlightURL by @mesejo in [#1181](https://github.com/xorq-labs/xorq/pull/1181)
- Remove row_number hack for gen_splits by @hussainsultan in [#1193](https://github.com/xorq-labs/xorq/pull/1193)
- Remove print in elide_cache_node by @mesejo in [#1228](https://github.com/xorq-labs/xorq/pull/1228)

### New Contributors
* @sanajitjana made their first contribution in [#1245](https://github.com/xorq-labs/xorq/pull/1245)

## [0.3.0] - 2025-07-28
### Details
#### Added
- Add expression format concept page by @mesejo in [#1159](https://github.com/xorq-labs/xorq/pull/1159)

## [0.2.5] - 2025-07-26
### Details

#### Added
- Add `xorq init` by @dlovell in [#1117](https://github.com/xorq-labs/xorq/pull/1117)
- Add cryptography as a core dependency by @dlovell in [#1123](https://github.com/xorq-labs/xorq/pull/1123)
- Add google verification to docs by @mesejo in [#1126](https://github.com/xorq-labs/xorq/pull/1126)
- Add penguins template to xorq init by @mesejo in [#1134](https://github.com/xorq-labs/xorq/pull/1134)
- Add DropNull op translation by @mesejo in [#1135](https://github.com/xorq-labs/xorq/pull/1135)
- Add caching concept by @mesejo in [#1154](https://github.com/xorq-labs/xorq/pull/1154)

#### Changed
- Test installation for multiple Python versions and OS by @mesejo in [#1107](https://github.com/xorq-labs/xorq/pull/1107)
- Uv-build by @dlovell in [#1132](https://github.com/xorq-labs/xorq/pull/1132)
- Run slow tests in a different runner by @mesejo in [#1087](https://github.com/xorq-labs/xorq/pull/1087)
- Refactor reference structure by @mesejo in [#1129](https://github.com/xorq-labs/xorq/pull/1129)
- Readme graphic by @hussainsultan in [#1150](https://github.com/xorq-labs/xorq/pull/1150)
- Move functions to translate.py by @mesejo in [#1152](https://github.com/xorq-labs/xorq/pull/1152)
- Make con optional in deferred_read by @mesejo in [#1142](https://github.com/xorq-labs/xorq/pull/1142)
- Xorq serve inference by @dlovell in [#1143](https://github.com/xorq-labs/xorq/pull/1143)
- Update quickstart tutorial to reflect CLI-centric approach by @hussainsultan in [#1157](https://github.com/xorq-labs/xorq/pull/1157)
- Update 10_minutes_xorq_tour by @mesejo in [#1151](https://github.com/xorq-labs/xorq/pull/1151)

#### Fixed
- Use Path.name instead of Path.stem in run_command by @mesejo in [#1118](https://github.com/xorq-labs/xorq/pull/1118)
- Update for xorq-hash-cache rename by @dlovell in [#1122](https://github.com/xorq-labs/xorq/pull/1122)
- Fix quoting in google indexing by @mesejo in [#1127](https://github.com/xorq-labs/xorq/pull/1127)
- Use print_exc by @dlovell in [#1125](https://github.com/xorq-labs/xorq/pull/1125)
- Use port and host args in serve by @mesejo in [#1130](https://github.com/xorq-labs/xorq/pull/1130)
- Better type inference for LogisticRegression by @dlovell in [#1136](https://github.com/xorq-labs/xorq/pull/1136)
- Update for xorq-hash-cache by @dlovell in [#1131](https://github.com/xorq-labs/xorq/pull/1131)
- Port and host args handling by @mesejo in [#1144](https://github.com/xorq-labs/xorq/pull/1144)
- Use expr.ls.uncached when finding backend by @mesejo in [#1141](https://github.com/xorq-labs/xorq/pull/1141)
- Fix run commands by @dlovell in [#1153](https://github.com/xorq-labs/xorq/pull/1153)
- Deferred_read_* methods by @mesejo in [#1155](https://github.com/xorq-labs/xorq/pull/1155)

#### Removed
- Serve_command: remove spurious kwargs by @dlovell in [#1145](https://github.com/xorq-labs/xorq/pull/1145)

## [0.2.4] - 2025-07-09
### Details
#### Added
- Add base methods from Expr by @mesejo in [#1093](https://github.com/xorq-labs/xorq/pull/1093)
- Add cache_dir to serve command by @mesejo in [#1106](https://github.com/xorq-labs/xorq/pull/1106)

#### Changed
- Feature store by @hussainsultan in [#1091](https://github.com/xorq-labs/xorq/pull/1091)
- Rename weather micro-libs to xorq-prefix by @dlovell in [#1096](https://github.com/xorq-labs/xorq/pull/1096)
- Singledispatch sklearn by @dlovell in [#1100](https://github.com/xorq-labs/xorq/pull/1100)
- Use snapshot in test_build_file_stability by @mesejo in [#1092](https://github.com/xorq-labs/xorq/pull/1092)
- Improve grid listing style by @mesejo in [#1101](https://github.com/xorq-labs/xorq/pull/1101)
- Improve ml section documentation by @mesejo in [#1099](https://github.com/xorq-labs/xorq/pull/1099)

#### Fixed
- Override base, not just editables by @dlovell in [#1095](https://github.com/xorq-labs/xorq/pull/1095)
- Correct backend reference in README by @IndexSeek in [#1097](https://github.com/xorq-labs/xorq/pull/1097)
- Deferred_read_csv: schema: use columns not types by @dlovell in [#1103](https://github.com/xorq-labs/xorq/pull/1103)
- Fix border output color by @mesejo in [#1104](https://github.com/xorq-labs/xorq/pull/1104)
- Generic handling of cached node by @dlovell in [#1105](https://github.com/xorq-labs/xorq/pull/1105)
- Structfield by @dlovell in [#1109](https://github.com/xorq-labs/xorq/pull/1109)
- Fetch penguins by @mesejo in [#1114](https://github.com/xorq-labs/xorq/pull/1114)

## New Contributors
* @IndexSeek made their first contribution in [#1097](https://github.com/xorq-labs/xorq/pull/1097)

## [0.2.3] - 2025-07-02
### Details

#### Added
- Support list of paths in read_csv_rbr by @mesejo in [#927](https://github.com/xorq-labs/xorq/pull/927)
- Add snapshot filtering by @mesejo in [#937](https://github.com/xorq-labs/xorq/pull/937)
- Add python 3.13 to the test suite by @mesejo in [#947](https://github.com/xorq-labs/xorq/pull/947)
- Add upsert by @mesejo in [#938](https://github.com/xorq-labs/xorq/pull/938)
- Add xorq-cachix-{use,push} by @dlovell in [#948](https://github.com/xorq-labs/xorq/pull/948)
- Add tls_utils by @dlovell in [#966](https://github.com/xorq-labs/xorq/pull/966)
- Add set ops by @mesejo in [#970](https://github.com/xorq-labs/xorq/pull/970)
- Add missing string ops translation by @mesejo in [#969](https://github.com/xorq-labs/xorq/pull/969)
- Add .gitignore to .gitignore.template by @dlovell in [#999](https://github.com/xorq-labs/xorq/pull/999)
- Add lineage_utils by @hussainsultan in [#993](https://github.com/xorq-labs/xorq/pull/993)
- Add back opaque_ops by @mesejo in [#1012](https://github.com/xorq-labs/xorq/pull/1012)
- Add pipeline by @dlovell in [#1015](https://github.com/xorq-labs/xorq/pull/1015)
- Add ci-docs-preview workflow for netlify by @mesejo in [#1030](https://github.com/xorq-labs/xorq/pull/1030)
- Add YAML and build outputs in getting started by @hussainsultan in [#1063](https://github.com/xorq-labs/xorq/pull/1063)
- Add serve command by @hussainsultan in [#1019](https://github.com/xorq-labs/xorq/pull/1019)
- Add TSLKwargs to_disk and from_disk by @mesejo in [#1077](https://github.com/xorq-labs/xorq/pull/1077)

#### Changed
- Update postgres docker tag to v17.5 by @renovate[bot] in [#924](https://github.com/xorq-labs/xorq/pull/924)
- Update dependency ruff to v0.11.9 by @renovate[bot] in [#925](https://github.com/xorq-labs/xorq/pull/925)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.9 by @renovate[bot] in [#926](https://github.com/xorq-labs/xorq/pull/926)
- Update xorq-datafusion version by @mesejo in [#929](https://github.com/xorq-labs/xorq/pull/929)
- Update dependency ruff to v0.11.10 by @renovate[bot] in [#940](https://github.com/xorq-labs/xorq/pull/940)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.10 by @renovate[bot] in [#941](https://github.com/xorq-labs/xorq/pull/941)
- Update codecov/codecov-action action to v5.4.3 by @renovate[bot] in [#944](https://github.com/xorq-labs/xorq/pull/944)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.4 by @renovate[bot] in [#945](https://github.com/xorq-labs/xorq/pull/945)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.5 by @renovate[bot] in [#949](https://github.com/xorq-labs/xorq/pull/949)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.6 by @renovate[bot] in [#952](https://github.com/xorq-labs/xorq/pull/952)
- Disable cargo manager by @mesejo in [#953](https://github.com/xorq-labs/xorq/pull/953)
- Disable dask dependency updates by @mesejo in [#956](https://github.com/xorq-labs/xorq/pull/956)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.11 by @renovate[bot] in [#960](https://github.com/xorq-labs/xorq/pull/960)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.7 by @renovate[bot] in [#961](https://github.com/xorq-labs/xorq/pull/961)
- Update dependency ruff to v0.11.11 by @renovate[bot] in [#959](https://github.com/xorq-labs/xorq/pull/959)
- Update dependency coverage to v7.8.1 by @renovate[bot] in [#957](https://github.com/xorq-labs/xorq/pull/957)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.8 by @renovate[bot] in [#964](https://github.com/xorq-labs/xorq/pull/964)
- Update bitnami/minio docker tag to v2025.5.24 by @renovate[bot] in [#967](https://github.com/xorq-labs/xorq/pull/967)
- Update dependency coverage to v7.8.2 by @renovate[bot] in [#963](https://github.com/xorq-labs/xorq/pull/963)
- Update duckdb darwin override by @hussainsultan in [#968](https://github.com/xorq-labs/xorq/pull/968)
- Update dependency quartodoc to <0.10.1,>=0.7.2 by @renovate[bot] in [#972](https://github.com/xorq-labs/xorq/pull/972)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.12 by @renovate[bot] in [#975](https://github.com/xorq-labs/xorq/pull/975)
- Update dependency ruff to v0.11.12 by @renovate[bot] in [#974](https://github.com/xorq-labs/xorq/pull/974)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.9 by @renovate[bot] in [#977](https://github.com/xorq-labs/xorq/pull/977)
- Update dependency ipython to <9.4.0,>=8.19.0 by @renovate[bot] in [#980](https://github.com/xorq-labs/xorq/pull/980)
- Update dependency pytest to v8.4.0 by @renovate[bot] in [#982](https://github.com/xorq-labs/xorq/pull/982)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.10 by @renovate[bot] in [#984](https://github.com/xorq-labs/xorq/pull/984)
- Update dependency python to v3.13.4 by @renovate[bot] in [#986](https://github.com/xorq-labs/xorq/pull/986)
- Make normalize_filenames accepts glob pattern by @mesejo in [#934](https://github.com/xorq-labs/xorq/pull/934)
- Versioned pins by @dlovell in [#991](https://github.com/xorq-labs/xorq/pull/991)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.11 by @renovate[bot] in [#989](https://github.com/xorq-labs/xorq/pull/989)
- No .gitignore in version control by @dlovell in [#994](https://github.com/xorq-labs/xorq/pull/994)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.12 by @renovate[bot] in [#998](https://github.com/xorq-labs/xorq/pull/998)
- Update trinodb/trino docker tag to v476 by @renovate[bot] in [#997](https://github.com/xorq-labs/xorq/pull/997)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.13 by @renovate[bot] in [#996](https://github.com/xorq-labs/xorq/pull/996)
- Update dependency ruff to v0.11.13 by @renovate[bot] in [#995](https://github.com/xorq-labs/xorq/pull/995)
- Update dependency quartodoc to <0.11.1,>=0.7.2 by @renovate[bot] in [#1003](https://github.com/xorq-labs/xorq/pull/1003)
- Update dependency blackdoc to v0.3.10 by @renovate[bot] in [#1004](https://github.com/xorq-labs/xorq/pull/1004)
- Update dependency quartodoc to <0.11.2,>=0.7.2 by @renovate[bot] in [#1006](https://github.com/xorq-labs/xorq/pull/1006)
- Update dependency coverage to v7.9.0 by @renovate[bot] in [#1007](https://github.com/xorq-labs/xorq/pull/1007)
- Update dependency pytest-cov to v6.2.0 by @renovate[bot] in [#1008](https://github.com/xorq-labs/xorq/pull/1008)
- Make FlightUDXF use mtls by default by @mesejo in [#1000](https://github.com/xorq-labs/xorq/pull/1000)
- Make udwf buildable by @mesejo in [#1005](https://github.com/xorq-labs/xorq/pull/1005)
- Update dependency pytest-cov to v6.2.1 by @renovate[bot] in [#1009](https://github.com/xorq-labs/xorq/pull/1009)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.13 by @renovate[bot] in [#1011](https://github.com/xorq-labs/xorq/pull/1011)
- Update dependency coverage to v7.9.1 by @renovate[bot] in [#1017](https://github.com/xorq-labs/xorq/pull/1017)
- Update dependency blackdoc to v0.4.0 by @renovate[bot] in [#1018](https://github.com/xorq-labs/xorq/pull/1018)
- Flight backend create by @hussainsultan in [#1021](https://github.com/xorq-labs/xorq/pull/1021)
- Update actions/create-github-app-token action to v1.12.0 by @renovate[bot] in [#1031](https://github.com/xorq-labs/xorq/pull/1031)
- Update astral-sh/setup-uv action to v6 by @renovate[bot] in [#1033](https://github.com/xorq-labs/xorq/pull/1033)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.12.0 by @renovate[bot] in [#1024](https://github.com/xorq-labs/xorq/pull/1024)
- Update dependency trino to v0.335.0 by @renovate[bot] in [#1023](https://github.com/xorq-labs/xorq/pull/1023)
- Update actions/create-github-app-token action to v2 by @renovate[bot] in [#1032](https://github.com/xorq-labs/xorq/pull/1032)
- Update extractions/setup-just action to v3 by @renovate[bot] in [#1034](https://github.com/xorq-labs/xorq/pull/1034)
- Update dependency ruff to v0.12.0 by @renovate[bot] in [#1022](https://github.com/xorq-labs/xorq/pull/1022)
- Update dependency pytest to v8.4.1 by @renovate[bot] in [#1029](https://github.com/xorq-labs/xorq/pull/1029)
- Set environment variables in ci-docs-preview workflow by @mesejo in [#1042](https://github.com/xorq-labs/xorq/pull/1042)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.14 by @renovate[bot] in [#1044](https://github.com/xorq-labs/xorq/pull/1044)
- Clean commands by @dlovell in [#1039](https://github.com/xorq-labs/xorq/pull/1039)
- Revert mintlify and migrate to netlify by @mesejo in [#1013](https://github.com/xorq-labs/xorq/pull/1013)
- Readme rewrite by @hussainsultan in [#1045](https://github.com/xorq-labs/xorq/pull/1045)
- Update astral-sh/setup-uv action to v6 by @renovate[bot] in [#1046](https://github.com/xorq-labs/xorq/pull/1046)
- Update extractions/setup-just action to v3 by @renovate[bot] in [#1047](https://github.com/xorq-labs/xorq/pull/1047)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.15 by @renovate[bot] in [#1050](https://github.com/xorq-labs/xorq/pull/1050)
- Update with penguins🐧 by @hussainsultan in [#1055](https://github.com/xorq-labs/xorq/pull/1055)
- Improve wording in README by @hussainsultan in [#1057](https://github.com/xorq-labs/xorq/pull/1057)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.12.1 by @renovate[bot] in [#1060](https://github.com/xorq-labs/xorq/pull/1060)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.17 by @renovate[bot] in [#1062](https://github.com/xorq-labs/xorq/pull/1062)
- Update xorq-datafusion version to 0.2.3 by @mesejo in [#1073](https://github.com/xorq-labs/xorq/pull/1073)
- Update dependency blackdoc to v0.4.1 by @renovate[bot] in [#1058](https://github.com/xorq-labs/xorq/pull/1058)
- Update dependency blackdoc to v0.4.1 by @renovate[bot] in [#1076](https://github.com/xorq-labs/xorq/pull/1076)
- Update dependency ruff to v0.12.1 by @renovate[bot] in [#1059](https://github.com/xorq-labs/xorq/pull/1059)
- Update dependency ipython to <9.5.0,>=8.19.0 by @renovate[bot] in [#1079](https://github.com/xorq-labs/xorq/pull/1079)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.18 by @renovate[bot] in [#1084](https://github.com/xorq-labs/xorq/pull/1084)
- Configure monthly PR creation by @mesejo in [#1085](https://github.com/xorq-labs/xorq/pull/1085)
- Make pyiceberg an optional by @dlovell in [#1035](https://github.com/xorq-labs/xorq/pull/1035)

#### Fixed
- Fix walking and checking by @dlovell in [#914](https://github.com/xorq-labs/xorq/pull/914)
- Classproperty by @dlovell in [#946](https://github.com/xorq-labs/xorq/pull/946)
- Update dependency fsspec to >=2024.6.1,<2025.5.1 by @renovate[bot] in [#954](https://github.com/xorq-labs/xorq/pull/954)
- Update dependency fsspec to >=2024.6.1,<2025.5.2 by @renovate[bot] in [#965](https://github.com/xorq-labs/xorq/pull/965)
- Update dependency datafusion to v47 by @renovate[bot] in [#971](https://github.com/xorq-labs/xorq/pull/971)
- Ensure expr results in a non-empty result by @dlovell in [#988](https://github.com/xorq-labs/xorq/pull/988)
- Xorqify all types by @dlovell in [#990](https://github.com/xorq-labs/xorq/pull/990)
- Clear out registry by @dlovell in [#1002](https://github.com/xorq-labs/xorq/pull/1002)
- Enable building of DatabaseTable by @mesejo in [#973](https://github.com/xorq-labs/xorq/pull/973)
- Use cloudpickle by @dlovell in [#1014](https://github.com/xorq-labs/xorq/pull/1014)
- Pass ibis schema instead of pyarrow by @hussainsultan in [#1037](https://github.com/xorq-labs/xorq/pull/1037)
- Store parquet files inside expr build dir by @mesejo in [#1010](https://github.com/xorq-labs/xorq/pull/1010)
- Use `large_binary` to intermediate state by @dlovell in [#1043](https://github.com/xorq-labs/xorq/pull/1043)
- Build for non SQL backends by @mesejo in [#1051](https://github.com/xorq-labs/xorq/pull/1051)
- Fix links in README by @mesejo in [#1052](https://github.com/xorq-labs/xorq/pull/1052)
- Uniform caching dir by @dlovell in [#1067](https://github.com/xorq-labs/xorq/pull/1067)
- Test_default_caching_dir on windows by @mesejo in [#1070](https://github.com/xorq-labs/xorq/pull/1070)
- Update 10_minutes ParquetStorage usage by @mesejo in [#1072](https://github.com/xorq-labs/xorq/pull/1072)
- Fix theme minor issues by @mesejo in [#1078](https://github.com/xorq-labs/xorq/pull/1078)
- Build stability by @dlovell in [#1064](https://github.com/xorq-labs/xorq/pull/1064)
- Replace InMemoryTable and DatabaseTable behind opaque ops by @mesejo in [#1080](https://github.com/xorq-labs/xorq/pull/1080)

#### Removed
- Remove read_sqlite by @mesejo in [#987](https://github.com/xorq-labs/xorq/pull/987)
- Remove dead code by @mesejo in [#1001](https://github.com/xorq-labs/xorq/pull/1001)
- Remove rust toolchain from nix configs by @hussainsultan in [#1020](https://github.com/xorq-labs/xorq/pull/1020)
- Remove to_pyarrow transformation by @mesejo in [#1040](https://github.com/xorq-labs/xorq/pull/1040)
- Remove empty example section by @mesejo in [#1086](https://github.com/xorq-labs/xorq/pull/1086)

## [0.2.2] - 2025-05-08
### Details

#### Added
- Support StringToDate in build by @mesejo in [#892](https://github.com/xorq-labs/xorq/pull/892)
- Add ArrayAny and ArrayAll to xorq backend by @mesejo in [#893](https://github.com/xorq-labs/xorq/pull/893)
- Add IsInf and IsNan ops by @mesejo in [#898](https://github.com/xorq-labs/xorq/pull/898)
- Add pyiceberg backend by @mesejo in [#910](https://github.com/xorq-labs/xorq/pull/910)

#### Changed
- Update dependency ruff to v0.11.7 by @renovate[bot] in [#883](https://github.com/xorq-labs/xorq/pull/883)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.7 by @renovate[bot] in [#884](https://github.com/xorq-labs/xorq/pull/884)
- Update astral-sh/setup-uv action to v6 by @renovate[bot] in [#880](https://github.com/xorq-labs/xorq/pull/880)
- Test library as an installed wheel by @mesejo in [#885](https://github.com/xorq-labs/xorq/pull/885)
- Update dependency ipython to <9.3.0,>=8.19.0 by @renovate[bot] in [#889](https://github.com/xorq-labs/xorq/pull/889)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.6.17 by @renovate[bot] in [#891](https://github.com/xorq-labs/xorq/pull/891)
- Ensure requests is installed for examples by @mesejo in [#890](https://github.com/xorq-labs/xorq/pull/890)
- Run tests mark with s3 in workflow by @mesejo in [#900](https://github.com/xorq-labs/xorq/pull/900)
- Ensure dependencies are resolved against PyPI index by @mesejo in [#901](https://github.com/xorq-labs/xorq/pull/901)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.0 by @renovate[bot] in [#902](https://github.com/xorq-labs/xorq/pull/902)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.2 by @renovate[bot] in [#903](https://github.com/xorq-labs/xorq/pull/903)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.8 by @renovate[bot] in [#905](https://github.com/xorq-labs/xorq/pull/905)
- Trace utils by @dlovell in [#874](https://github.com/xorq-labs/xorq/pull/874)
- Darwin override for grpcio by @hussainsultan in [#881](https://github.com/xorq-labs/xorq/pull/881)
- Update dependency ruff to v0.11.8 by @renovate[bot] in [#904](https://github.com/xorq-labs/xorq/pull/904)
- Update dependency trino to v0.334.0 by @renovate[bot] in [#908](https://github.com/xorq-labs/xorq/pull/908)
- Migrate to xorq-datafusion by @mesejo in [#792](https://github.com/xorq-labs/xorq/pull/792)
- Update astral-sh/setup-uv action to v6 by @renovate[bot] in [#911](https://github.com/xorq-labs/xorq/pull/911)
- Hook up kwargs in client.upload_data by @hussainsultan in [#917](https://github.com/xorq-labs/xorq/pull/917)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.7.3 by @renovate[bot] in [#921](https://github.com/xorq-labs/xorq/pull/921)

#### Fixed
- DevShells.impure: don't require commands to build by @dlovell in [#861](https://github.com/xorq-labs/xorq/pull/861)
- Register translation for PosixPath by @mesejo in [#888](https://github.com/xorq-labs/xorq/pull/888)
- Update dependency pyarrow to v20 by @renovate[bot] in [#895](https://github.com/xorq-labs/xorq/pull/895)
- Change _translate_type to translate yaml by @mesejo in [#897](https://github.com/xorq-labs/xorq/pull/897)
- Ensure inclusion of env_templates by @dlovell in [#906](https://github.com/xorq-labs/xorq/pull/906)
- Flight server issues by @mesejo in [#922](https://github.com/xorq-labs/xorq/pull/922)

#### Removed
- Remove double prefix by @mesejo in [#896](https://github.com/xorq-labs/xorq/pull/896)
- Remove old rust build related code by @dlovell in [#912](https://github.com/xorq-labs/xorq/pull/912)

## [0.2.1] - 2025-04-25
### Details
This release includes numerous additions, like MCP server support, GC Storage integration, and OTEL instrumentation,
alongside extensive updates to dependencies and developer tools through Renovate bot automation.
Multiple fixes addressed type handling, schema management, and file reading functionality across various object storage, including S3 and GCS. Several refactoring efforts improved code organization by factoring out helpers, enabling features like memtable, AggUDF,
and ExprScalarUDF while removing redundant components like the compiler and external dependencies.

#### Added
- Add mcp server example by @hussainsultan in [#731](https://github.com/xorq-labs/xorq/pull/731)
- Add files for pure-pypi uv env by @dlovell in [#742](https://github.com/xorq-labs/xorq/pull/742)
- Add workflow for checking PR titles by @mesejo in [#716](https://github.com/xorq-labs/xorq/pull/716)
- Add default value to expr_name by @dlovell in [#748](https://github.com/xorq-labs/xorq/pull/748)
- Add top level --pdb and drop into post mortem on failure by @dlovell in [#753](https://github.com/xorq-labs/xorq/pull/753)
- Additional checks by @dlovell in [#810](https://github.com/xorq-labs/xorq/pull/810)
- Add test for query schema action by @hussainsultan in [#822](https://github.com/xorq-labs/xorq/pull/822)
- Add normalization GCS path by @mesejo in [#829](https://github.com/xorq-labs/xorq/pull/829)
- Add GCStorage by @dlovell in [#838](https://github.com/xorq-labs/xorq/pull/838)
- Add virtualenv-default by @dlovell in [#841](https://github.com/xorq-labs/xorq/pull/841)
- Add read_record_batches to Snowflake Backend by @mesejo in [#834](https://github.com/xorq-labs/xorq/pull/834)
- Add env_utils, EnvConfigable by @dlovell in [#843](https://github.com/xorq-labs/xorq/pull/843)
- Add env vars to reduce uv actions by @dlovell in [#844](https://github.com/xorq-labs/xorq/pull/844)
- Add otel instrumentation by @dlovell in [#845](https://github.com/xorq-labs/xorq/pull/845)
- Add get_object_metadata to SessionContext by @mesejo in [#865](https://github.com/xorq-labs/xorq/pull/865)
- Add normalization for s3 and gcs objects by @mesejo in [#871](https://github.com/xorq-labs/xorq/pull/871)

#### Changed
- Update README with xorq info by @mesejo in [#741](https://github.com/xorq-labs/xorq/pull/741)
- Make github-actions dependencies pin by @mesejo in [#744](https://github.com/xorq-labs/xorq/pull/744)
- Update dependency node to v22 by @renovate[bot] in [#743](https://github.com/xorq-labs/xorq/pull/743)
- Pin dependencies by @renovate[bot] in [#745](https://github.com/xorq-labs/xorq/pull/745)
- Enable writing to stdout by @dlovell in [#757](https://github.com/xorq-labs/xorq/pull/757)
- Update to datafusion 46 by @mesejo in [#724](https://github.com/xorq-labs/xorq/pull/724)
- Define fixture fixture_dir by @dlovell in [#761](https://github.com/xorq-labs/xorq/pull/761)
- Enable renovatebot for pre-commit dependencies by @mesejo in [#770](https://github.com/xorq-labs/xorq/pull/770)
- Make git diff message explicit and descriptive by @mesejo in [#774](https://github.com/xorq-labs/xorq/pull/774)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.6.11 by @renovate[bot] in [#773](https://github.com/xorq-labs/xorq/pull/773)
- Upgrade requirements-dev.txt to uv 0.6.11 format by @mesejo in [#775](https://github.com/xorq-labs/xorq/pull/775)
- Update pre-commit hook codespell-project/codespell to v2.4.1 by @renovate[bot] in [#771](https://github.com/xorq-labs/xorq/pull/771)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.2 by @renovate[bot] in [#772](https://github.com/xorq-labs/xorq/pull/772)
- Enable xorq buildable by @dlovell in [#764](https://github.com/xorq-labs/xorq/pull/764)
- Update dependency coverage to v7.8.0 by @renovate[bot] in [#769](https://github.com/xorq-labs/xorq/pull/769)
- Centralised postgres connection fixture by @mesejo in [#776](https://github.com/xorq-labs/xorq/pull/776)
- Register Alias in ibis_yaml translate by @dlovell in [#783](https://github.com/xorq-labs/xorq/pull/783)
- Register Round by @dlovell in [#790](https://github.com/xorq-labs/xorq/pull/790)
- Update dependency pytest-cov to v6.1.0 by @renovate[bot] in [#791](https://github.com/xorq-labs/xorq/pull/791)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.6.12 by @renovate[bot] in [#796](https://github.com/xorq-labs/xorq/pull/796)
- Enable memtable by @dlovell in [#784](https://github.com/xorq-labs/xorq/pull/784)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.4 by @renovate[bot] in [#800](https://github.com/xorq-labs/xorq/pull/800)
- Update bitnami/minio docker tag to v2025.4.3 by @renovate[bot] in [#801](https://github.com/xorq-labs/xorq/pull/801)
- Update dependency ruff to v0.11.4 by @renovate[bot] in [#799](https://github.com/xorq-labs/xorq/pull/799)
- Enable memtable test by @mesejo in [#804](https://github.com/xorq-labs/xorq/pull/804)
- Enable `AggUDF` by @dlovell in [#807](https://github.com/xorq-labs/xorq/pull/807)
- Update dependency pytest-cov to v6.1.1 by @renovate[bot] in [#808](https://github.com/xorq-labs/xorq/pull/808)
- Factor out helpers by @dlovell in [#811](https://github.com/xorq-labs/xorq/pull/811)
- Make PR description compact by @mesejo in [#814](https://github.com/xorq-labs/xorq/pull/814)
- Update codecov badge in README by @mesejo in [#825](https://github.com/xorq-labs/xorq/pull/825)
- Rationalize helpers by @dlovell in [#818](https://github.com/xorq-labs/xorq/pull/818)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.6.13 by @renovate[bot] in [#821](https://github.com/xorq-labs/xorq/pull/821)
- Update dependency ipython to <9.2.0,>=8.19.0 by @renovate[bot] in [#815](https://github.com/xorq-labs/xorq/pull/815)
- Enable exprscalarudf by @dlovell in [#813](https://github.com/xorq-labs/xorq/pull/813)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.6.14 by @renovate[bot] in [#831](https://github.com/xorq-labs/xorq/pull/831)
- Update bitnami/minio docker tag to v2025.4.8 by @renovate[bot] in [#827](https://github.com/xorq-labs/xorq/pull/827)
- Update dependency ruff to v0.11.5 by @renovate[bot] in [#832](https://github.com/xorq-labs/xorq/pull/832)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.5 by @renovate[bot] in [#833](https://github.com/xorq-labs/xorq/pull/833)
- Use gcs built in uri ctor by @dlovell in [#839](https://github.com/xorq-labs/xorq/pull/839)
- Update google-github-actions/auth action to v2 by @renovate[bot] in [#835](https://github.com/xorq-labs/xorq/pull/835)
- Update pre-commit hook astral-sh/ruff-pre-commit to v0.11.6 by @renovate[bot] in [#847](https://github.com/xorq-labs/xorq/pull/847)
- Update dependency ruff to v0.11.6 by @renovate[bot] in [#846](https://github.com/xorq-labs/xorq/pull/846)
- Update dependency ruff to v0.11.6 by @renovate[bot] in [#848](https://github.com/xorq-labs/xorq/pull/848)
- Update codecov/codecov-action action to v5.4.2 by @renovate[bot] in [#842](https://github.com/xorq-labs/xorq/pull/842)
- Gcstorage improvement by @dlovell in [#863](https://github.com/xorq-labs/xorq/pull/863)
- Update pre-commit hook astral-sh/uv-pre-commit to v0.6.16 by @renovate[bot] in [#864](https://github.com/xorq-labs/xorq/pull/864)
- Update bitnami/minio docker tag to v2025.4.22 by @renovate[bot] in [#869](https://github.com/xorq-labs/xorq/pull/869)
- Avoid double rust compilation and use cargo cache by @mesejo in [#873](https://github.com/xorq-labs/xorq/pull/873)
- Update trinodb/trino docker tag to v475 by @renovate[bot] in [#876](https://github.com/xorq-labs/xorq/pull/876)
- Use python 3.10 by @mesejo in [#877](https://github.com/xorq-labs/xorq/pull/877)

#### Fixed
- Specify the correct type when raising on incorrect type by @dlovell in [#747](https://github.com/xorq-labs/xorq/pull/747)
- Require explicit variable for tests by @dlovell in [#749](https://github.com/xorq-labs/xorq/pull/749)
- Read_csv_rbr: ensure Schema by @dlovell in [#751](https://github.com/xorq-labs/xorq/pull/751)
- Update dependency fsspec to >=2024.6.1,<2025.3.2 by @renovate[bot] in [#768](https://github.com/xorq-labs/xorq/pull/768)
- Test cli on select examples by @dlovell in [#763](https://github.com/xorq-labs/xorq/pull/763)
- Dont raise blocking raise by @dlovell in [#765](https://github.com/xorq-labs/xorq/pull/765)
- Read with schema by @dlovell in [#766](https://github.com/xorq-labs/xorq/pull/766)
- Fix Mod deserialization by @dlovell in [#778](https://github.com/xorq-labs/xorq/pull/778)
- Update dependency fsspec to >=2024.6.1,<2025.3.3 by @renovate[bot] in [#780](https://github.com/xorq-labs/xorq/pull/780)
- Read: capture read_kwargs by @dlovell in [#777](https://github.com/xorq-labs/xorq/pull/777)
- Typo in modification time caching strategy by @hussainsultan in [#803](https://github.com/xorq-labs/xorq/pull/803)
- Enable `CachedNode` by @dlovell in [#806](https://github.com/xorq-labs/xorq/pull/806)
- Sundry fixes by @dlovell in [#819](https://github.com/xorq-labs/xorq/pull/819)
- Update rust crate tokio to v1.44.2 [security] by @renovate[bot] in [#823](https://github.com/xorq-labs/xorq/pull/823)
- Prevent optional dependency leakage by @dlovell in [#840](https://github.com/xorq-labs/xorq/pull/840)
- Subprocess not monkeypatch by @dlovell in [#849](https://github.com/xorq-labs/xorq/pull/849)
- Enable __main__ `curry`/`functools.lru_cache` by @dlovell in [#856](https://github.com/xorq-labs/xorq/pull/856)
- Clean up api by @dlovell in [#862](https://github.com/xorq-labs/xorq/pull/862)
- Read_csv from s3 URL by @mesejo in [#852](https://github.com/xorq-labs/xorq/pull/852)
- Update otel_utils to last EnvConfigable version by @mesejo in [#870](https://github.com/xorq-labs/xorq/pull/870)
- Skip setting env variables in profiles.py example by @mesejo in [#875](https://github.com/xorq-labs/xorq/pull/875)
- Use env var contextmanager whenever get_con is invoked by @dlovell in [#879](https://github.com/xorq-labs/xorq/pull/879)
- Include env_templates files in wheel by @mesejo in [#882](https://github.com/xorq-labs/xorq/pull/882)

#### Removed
- Remove redundant compiler by @mesejo in [#756](https://github.com/xorq-labs/xorq/pull/756)
- Remove tenacity from examples by @mesejo in [#759](https://github.com/xorq-labs/xorq/pull/759)
- Remove commintlint by @mesejo in [#779](https://github.com/xorq-labs/xorq/pull/779)

## [0.2.0] - 2025-03-27
### Details
This release enhances xorq with ExprScalarUDF walk_nodes support, multi-duck vignette, import_from_gist functionality, 
and type annotations for deferred reading functions. Key changes centralize parquet fixtures and generalize OpenAI invocation. 
Fixes address Postgres HTTP Parquet reading, backend detection, command hashes, and dictionary registration. 
PyO3 warnings and unused exchanger components were removed.

#### Added
- Add ExprScalarUDF to walk_nodes by @dlovell in [#693](https://github.com/xorq-labs/xorq/pull/693)
- Add hn part4 by @hussainsultan in [#713](https://github.com/xorq-labs/xorq/pull/713)
- Add multi-duck vignette by @hussainsultan in [#719](https://github.com/xorq-labs/xorq/pull/719)
- Add import_from_gist by @dlovell in [#733](https://github.com/xorq-labs/xorq/pull/733)
- Add uv section by @mesejo in [#730](https://github.com/xorq-labs/xorq/pull/730)
- Add type annotations to deferred_read_csv and deferred_read_parquet by @soheil-star01 in [#738](https://github.com/xorq-labs/xorq/pull/738)

#### Changed
- ParquetStorage to build and run by @mesejo in [#684](https://github.com/xorq-labs/xorq/pull/684)
- Centralize definition of parquet_dir fixture by @dlovell in [#722](https://github.com/xorq-labs/xorq/pull/722)
- Generalize openai invocation by @dlovell in [#732](https://github.com/xorq-labs/xorq/pull/732)
- Connect_examples pass kwargs by @dlovell in [#736](https://github.com/xorq-labs/xorq/pull/736)

#### Fixed
- Postgres deferred_read_parquet fails for http source by @mesejo in [#708](https://github.com/xorq-labs/xorq/pull/708)
- Spurious backend in _find_backend by @mesejo in [#717](https://github.com/xorq-labs/xorq/pull/717)
- Update expected command hashes by @dlovell in [#734](https://github.com/xorq-labs/xorq/pull/734)
- Register dict by @dlovell in [#735](https://github.com/xorq-labs/xorq/pull/735)

#### Removed
- Remove PyO3 migration warnings by @mesejo in [#707](https://github.com/xorq-labs/xorq/pull/707)
- Remove unused exchanger by @mesejo in [#715](https://github.com/xorq-labs/xorq/pull/715)

## New Contributors
* @soheil-star01 made their first contribution in [#738](https://github.com/xorq-labs/xorq/pull/738)

## [0.1.17] - 2025-03-24
### Details
This release enhances xorq documentation with new quickstart guides, HN dataset tutorials, normalization helpers, 
In the functionality side we added ListActionsAction. We upgraded to DataFusion 45, improved testing infrastructure, and refined core concepts documentation. 
Key fixes address expression optimization, Darwin builds for Python 3.10/3.11, and various dependency updates to ruff, async-trait, and arrow.

#### Added
- Add quickstart by @hussainsultan in [#654](https://github.com/xorq-labs/xorq/pull/654)
- Add helpers to identify normalization issues by @dlovell in [#669](https://github.com/xorq-labs/xorq/pull/669)
- Add exchangers to FlightServer constructor by @dlovell in [#671](https://github.com/xorq-labs/xorq/pull/671)
- Add hn quickstart example by @hussainsultan in [#675](https://github.com/xorq-labs/xorq/pull/675)
- Add part 1 of hn data tutorial by @hussainsultan in [#661](https://github.com/xorq-labs/xorq/pull/661)
- Add hn data tutorial part 2 by @hussainsultan in [#663](https://github.com/xorq-labs/xorq/pull/663)
- ToolsPackages: add gh by @dlovell in [#673](https://github.com/xorq-labs/xorq/pull/673)
- Add ListActionsAction by @dlovell in [#706](https://github.com/xorq-labs/xorq/pull/706)

#### Changed
- Update dependency ruff to v0.10.0 by @renovate[bot] in [#653](https://github.com/xorq-labs/xorq/pull/653)
- Update extractions/setup-just action to v3 by @renovate[bot] in [#658](https://github.com/xorq-labs/xorq/pull/658)
- Update dependency ruff to v0.11.0 by @renovate[bot] in [#657](https://github.com/xorq-labs/xorq/pull/657)
- Update CONTRIBUTING.md by @dlovell in [#664](https://github.com/xorq-labs/xorq/pull/664)
- Mark snapshot tests by @dlovell in [#665](https://github.com/xorq-labs/xorq/pull/665)
- Update dependency coverage to v7.7.0 by @renovate[bot] in [#666](https://github.com/xorq-labs/xorq/pull/666)
- Update readme to use similar language as docs by @hussainsultan in [#674](https://github.com/xorq-labs/xorq/pull/674)
- Update dependency pre-commit to v4.2.0 by @renovate[bot] in [#681](https://github.com/xorq-labs/xorq/pull/681)
- Update trinodb/trino docker tag to v473 by @renovate[bot] in [#685](https://github.com/xorq-labs/xorq/pull/685)
- Update to datafusion 45 by @mesejo in [#672](https://github.com/xorq-labs/xorq/pull/672)
- Change url in test_read_csv_from_url by @mesejo in [#688](https://github.com/xorq-labs/xorq/pull/688)
- Move tests to xorq/tests by @mesejo in [#689](https://github.com/xorq-labs/xorq/pull/689)
- Improve core concepts by @hussainsultan in [#686](https://github.com/xorq-labs/xorq/pull/686)
- Update dependency ruff to v0.11.1 by @renovate[bot] in [#691](https://github.com/xorq-labs/xorq/pull/691)
- Update dependency ruff to v0.11.2 by @renovate[bot] in [#698](https://github.com/xorq-labs/xorq/pull/698)
- Convert expr to table by @mesejo in [#695](https://github.com/xorq-labs/xorq/pull/695)
- Update trinodb/trino docker tag to v474 by @renovate[bot] in [#702](https://github.com/xorq-labs/xorq/pull/702)
- Update dependency coverage to v7.7.1 by @renovate[bot] in [#697](https://github.com/xorq-labs/xorq/pull/697)
- Hotfix darwin build for 3.10,3.11 by @dlovell in [#704](https://github.com/xorq-labs/xorq/pull/704)

#### Fixed
- Update rust crate async-trait to v0.1.88 by @renovate[bot] in [#656](https://github.com/xorq-labs/xorq/pull/656)
- Invoke inspect when explicitly requested in normalize_seq_with_caller by @dlovell in [#668](https://github.com/xorq-labs/xorq/pull/668)
- Warning for not using raw string in regex by @ghoersti in [#676](https://github.com/xorq-labs/xorq/pull/676)
- Update flake inputs to build with rust 1.85.0 by @dlovell in [#690](https://github.com/xorq-labs/xorq/pull/690)
- Avoid duplicated execution of expr by removing read_all by @mesejo in [#677](https://github.com/xorq-labs/xorq/pull/677)
- Update rust crate arrow to v54.3.0 by @renovate[bot] in [#700](https://github.com/xorq-labs/xorq/pull/700)
- Make action_body a dict by @mesejo in [#692](https://github.com/xorq-labs/xorq/pull/692)

## [0.1.16] - 2025-03-13
### Details
#### Added
- Add tutorials intro section by @mesejo in [#634](https://github.com/xorq-labs/xorq/pull/634)

#### Changed
- Update bitnami/minio docker tag to v2025.3.12 by @renovate[bot] in [#649](https://github.com/xorq-labs/xorq/pull/649)
- Update tutorial with new sklearn functions by @mesejo in [#645](https://github.com/xorq-labs/xorq/pull/645)
- Expose deferred_reads as top level by @mesejo in [#646](https://github.com/xorq-labs/xorq/pull/646)
- Make udf top level by @mesejo in [#647](https://github.com/xorq-labs/xorq/pull/647)

#### Fixed
- Infer suffix in read_(parquet/csv) by @mesejo in [#639](https://github.com/xorq-labs/xorq/pull/639)
- Special case for postgres in case of complex types by @dlovell in [#644](https://github.com/xorq-labs/xorq/pull/644)
- Update rust crate tokio to v1.44.1 by @renovate[bot] in [#650](https://github.com/xorq-labs/xorq/pull/650)

## [0.1.15] - 2025-03-11
### Details
This release adds a new CLI to xorq. Additionally, it improves the architecture 
through consolidated serialization, better caching, and an improved Flight server implementation. Dependencies were updated across the board, 
the codebase was streamlined by removing unnecessary components, and several critical bugs were fixed to improve stability and reliability.

#### Added
- FlightServer: add con and client as properties by @dlovell in [#568](https://github.com/xorq-labs/xorq/pull/568)
- Add xorq build cli command by @mesejo in [#567](https://github.com/xorq-labs/xorq/pull/567)
- Add importing of notebooks by @mesejo in [#577](https://github.com/xorq-labs/xorq/pull/577)
- Add deferred_fit_predict by @dlovell in [#595](https://github.com/xorq-labs/xorq/pull/595)
- Add overview image by @hussainsultan in [#605](https://github.com/xorq-labs/xorq/pull/605)
- Add to_json/to_csv by @mesejo in [#604](https://github.com/xorq-labs/xorq/pull/604)
- Add run cli command by @mesejo in [#581](https://github.com/xorq-labs/xorq/pull/581)
- Add examples tab by @mesejo in [#608](https://github.com/xorq-labs/xorq/pull/608)
- Add run section of build and run tutorial by @mesejo in [#637](https://github.com/xorq-labs/xorq/pull/637)

#### Changed
- Update dependency ruff to v0.9.7 by @renovate[bot] in [#558](https://github.com/xorq-labs/xorq/pull/558)
- Consolidate YAML/SQL serialization by @hussainsultan in [#525](https://github.com/xorq-labs/xorq/pull/525)
- Move custom types to source file by @mesejo in [#566](https://github.com/xorq-labs/xorq/pull/566)
- Extract postgres extra by @mesejo in [#571](https://github.com/xorq-labs/xorq/pull/571)
- Update codecov/codecov-action action to v5.4.0 by @renovate[bot] in [#574](https://github.com/xorq-labs/xorq/pull/574)
- Update cli docstring by @mesejo in [#575](https://github.com/xorq-labs/xorq/pull/575)
- Migrate docs to mintlify by @mesejo in [#541](https://github.com/xorq-labs/xorq/pull/541)
- Update readme by @hussainsultan in [#580](https://github.com/xorq-labs/xorq/pull/580)
- Change api by @dlovell in [#582](https://github.com/xorq-labs/xorq/pull/582)
- Update dependency ruff to v0.9.8 by @renovate[bot] in [#583](https://github.com/xorq-labs/xorq/pull/583)
- Replace pydantic AnyURL with attrs by @mesejo in [#573](https://github.com/xorq-labs/xorq/pull/573)
- Update dependency ruff to v0.9.9 by @renovate[bot] in [#585](https://github.com/xorq-labs/xorq/pull/585)
- Update dependency ipython to v9 by @renovate[bot] in [#586](https://github.com/xorq-labs/xorq/pull/586)
- Update bitnami/minio docker tag to v2025.2.28 by @renovate[bot] in [#587](https://github.com/xorq-labs/xorq/pull/587)
- Default pdb to ipython TerminalPdb by @dlovell in [#590](https://github.com/xorq-labs/xorq/pull/590)
- Update dependency pytest to v8.3.5 by @renovate[bot] in [#591](https://github.com/xorq-labs/xorq/pull/591)
- Create cache module by @mesejo in [#579](https://github.com/xorq-labs/xorq/pull/579)
- Update rust toolchain version by @mesejo in [#597](https://github.com/xorq-labs/xorq/pull/597)
- Profile docs& guide by @ghoersti in [#602](https://github.com/xorq-labs/xorq/pull/602)
- Update overview page with benefits and painpoints by @hussainsultan in [#607](https://github.com/xorq-labs/xorq/pull/607)
- Update for ParquetCacheStorage -> ParquetStorage change by @dlovell in [#606](https://github.com/xorq-labs/xorq/pull/606)
- Use connect_env by @mesejo in [#611](https://github.com/xorq-labs/xorq/pull/611)
- Update overview page by @hussainsultan in [#615](https://github.com/xorq-labs/xorq/pull/615)
- Repr of opaque nodes by @mesejo in [#596](https://github.com/xorq-labs/xorq/pull/596)
- Refactor FlightServer code by @mesejo in [#616](https://github.com/xorq-labs/xorq/pull/616)
- Update dependency ruff to v0.9.10 by @renovate[bot] in [#617](https://github.com/xorq-labs/xorq/pull/617)
- Update trinodb/trino docker tag to v472 by @renovate[bot] in [#622](https://github.com/xorq-labs/xorq/pull/622)
- Bump ring from 0.17.8 to 0.17.13 by @dependabot[bot] in [#626](https://github.com/xorq-labs/xorq/pull/626)
- Expose datatypes as part of xorq by @mesejo in [#578](https://github.com/xorq-labs/xorq/pull/578)
- Enable serde for connections by @dlovell in [#630](https://github.com/xorq-labs/xorq/pull/630)

#### Fixed
- Update dependency datafusion to v45 by @renovate[bot] in [#563](https://github.com/xorq-labs/xorq/pull/563)
- Update rust crate async-trait to v0.1.87 by @renovate[bot] in [#594](https://github.com/xorq-labs/xorq/pull/594)
- Dedupe yaml serialization by @hussainsultan in [#589](https://github.com/xorq-labs/xorq/pull/589)
- Default to dynamic FlightUrl port by @dlovell in [#603](https://github.com/xorq-labs/xorq/pull/603)
- Default_backend should xorq by @mesejo in [#609](https://github.com/xorq-labs/xorq/pull/609)
- Flight caching by @dlovell in [#610](https://github.com/xorq-labs/xorq/pull/610)
- Mark remote tables so clean up won't interfere with others by @dlovell in [#613](https://github.com/xorq-labs/xorq/pull/613)
- Update dependency fsspec to >=2024.6.1,<2025.3.1 by @renovate[bot] in [#618](https://github.com/xorq-labs/xorq/pull/618)
- Update rust crate tokio to v1.44.0 by @renovate[bot] in [#621](https://github.com/xorq-labs/xorq/pull/621)
- Update rust crate arrow-ord to v53.4.1 by @renovate[bot] in [#620](https://github.com/xorq-labs/xorq/pull/620)

#### Removed
- Remove predict_xgb related code by @mesejo in [#562](https://github.com/xorq-labs/xorq/pull/562)
- Remove sqlalchemy dependency by @mesejo in [#572](https://github.com/xorq-labs/xorq/pull/572)
- Remove netlify workflows by @mesejo in [#576](https://github.com/xorq-labs/xorq/pull/576)

## [0.1.14] - 2025-02-20
### Details
This release marks the project's rebranding to xorq, accompanied by significant architectural improvements including the 
addition of FlightServer and ExprScalarUDF. The update integrates ibis functionality, enhances logging systems, 
and includes various dependency updates. Notable bug fixes address Python identifier validation and hash stability, 
while unnecessary dependencies have been removed to streamline the codebase.

#### Added
- Add FlightServer by @mesejo in [#474](https://github.com/letsql/letsql/pull/474)
- Add ordering arg to register_record_batch_reader by @mesejo in [#479](https://github.com/letsql/letsql/pull/479)
- Add ExprScalarUDF by @dlovell in [#532](https://github.com/letsql/letsql/pull/532)

#### Changed
- Refactor out hotfixing snowflake by @mesejo in [#509](https://github.com/letsql/letsql/pull/509)
- Update trinodb/trino docker tag to v470 by @renovate[bot] in [#512](https://github.com/letsql/letsql/pull/512)
- Update dependency ruff to v0.9.5 by @renovate[bot] in [#514](https://github.com/letsql/letsql/pull/514)
- Update bitnami/minio docker tag to v2025.2.7 by @renovate[bot] in [#526](https://github.com/letsql/letsql/pull/526)
- Update dependency coverage to v7.6.11 by @renovate[bot] in [#527](https://github.com/letsql/letsql/pull/527)
- Use get_print_logger instead of print by @dlovell in [#533](https://github.com/letsql/letsql/pull/533)
- Update dependency coverage to v7.6.12 by @renovate[bot] in [#530](https://github.com/letsql/letsql/pull/530)
- Update postgres docker tag to v17.3 by @renovate[bot] in [#535](https://github.com/letsql/letsql/pull/535)
- Register ibis datatypes, raise if not registered by @mesejo in [#538](https://github.com/letsql/letsql/pull/538)
- Transform datetime to bytes by @mesejo in [#540](https://github.com/letsql/letsql/pull/540)
- Vendor ibis by @mesejo in [#529](https://github.com/letsql/letsql/pull/529)
- Update actions/create-github-app-token action to v1.11.5 by @renovate[bot] in [#539](https://github.com/letsql/letsql/pull/539)
- Update dependency ruff to v0.9.6 by @renovate[bot] in [#528](https://github.com/letsql/letsql/pull/528)
- Wrap pins with examples by @mesejo in [#511](https://github.com/letsql/letsql/pull/511)
- Enable kwargless use of default name by @dlovell in [#545](https://github.com/letsql/letsql/pull/545)
- Clean vendoring by @mesejo in [#546](https://github.com/letsql/letsql/pull/546)
- Update bitnami/minio docker tag to v2025.2.18 by @renovate[bot] in [#554](https://github.com/letsql/letsql/pull/554)
- Update trinodb/trino docker tag to v471 by @renovate[bot] in [#555](https://github.com/letsql/letsql/pull/555)
- Rename to xorq by @mesejo in [#550](https://github.com/letsql/letsql/pull/550)

#### Fixed
- Convert name to valid Python identifier by @mesejo in [#508](https://github.com/letsql/letsql/pull/508)
- Update rust crate prost to v0.13.5 by @renovate[bot] in [#531](https://github.com/letsql/letsql/pull/531)
- Ensure stable hash for normalize_read by @dlovell in [#549](https://github.com/letsql/letsql/pull/549)

#### Removed
- Remove unwanted dependencies by @mesejo in [#551](https://github.com/letsql/letsql/pull/551)
- Remove replace_fix wrapper by @mesejo in [#553](https://github.com/letsql/letsql/pull/553)

## [0.1.13] - 2025-02-05
### Details
Enable caching for BigQuery

#### Added
- Add quickgrove example by @hussainsultan in [#499](https://github.com/letsql/letsql/pull/499)
- Add quickgrove to examples optional by @mesejo in [#501](https://github.com/letsql/letsql/pull/501)

#### Changed
- Enable caching bigquery exprs by @dlovell in [#486](https://github.com/letsql/letsql/pull/486)
- Snowflake-connector-python security update by @mesejo in [#489](https://github.com/letsql/letsql/pull/489)
- Update actions/create-github-app-token action to v1.11.2 by @renovate[bot] in [#492](https://github.com/letsql/letsql/pull/492)
- Update dependency ruff to v0.9.4 by @renovate[bot] in [#493](https://github.com/letsql/letsql/pull/493)
- Enable running entirely from pypi by @dlovell
- Invoke nix fmt by @dlovell
- Update dependency trino to v0.333.0 by @renovate[bot] in [#502](https://github.com/letsql/letsql/pull/502)
- Update actions/create-github-app-token action to v1.11.3 by @renovate[bot] in [#505](https://github.com/letsql/letsql/pull/505)
- Update bitnami/minio docker tag to v2025.2.3 by @renovate[bot] in [#507](https://github.com/letsql/letsql/pull/507)

#### Fixed
- Update rust crate async-trait to v0.1.86 by @renovate[bot] in [#494](https://github.com/letsql/letsql/pull/494)
- Update dependency fsspec to v2025 by @renovate[bot] in [#495](https://github.com/letsql/letsql/pull/495)
- Enable no rust build drv by @dlovell
- Ls.register: invoke correct method by @dlovell in [#500](https://github.com/letsql/letsql/pull/500)

#### Removed
- Remove poetry.lock by @mesejo in [#488](https://github.com/letsql/letsql/pull/488)
- Remove optimizer module by @mesejo in [#506](https://github.com/letsql/letsql/pull/506)
- Remove hotfix for Postgres by @mesejo in [#503](https://github.com/letsql/letsql/pull/503)
- Remove hotfix pandas by @mesejo in [#504](https://github.com/letsql/letsql/pull/504)

## [0.1.12] - 2025-01-29
### Details
This release introduces several key features including segmentation support, SQL caching optimization, a new hash(string) function, and QuickGrove UDF integration. 
Notable infrastructure improvements include upgrading to DataFusion v44, adding LargeUtf8 as a DataType, and implementing a standalone UV + Rust shell. 
The codebase underwent maintenance with multiple dependency updates and quality improvements, while fixes addressed DuckDB integration and documentation issues. 
Several components were removed for cleanup, including pre-register functionality and MarkedRemoteTable.

#### Added
- Add segmentation by @mesejo in [#389](https://github.com/letsql/letsql/pull/389)
- Add caching for to_sql by @mesejo in [#404](https://github.com/letsql/letsql/pull/404)
- Add hash(string) function by @mesejo in [#451](https://github.com/letsql/letsql/pull/451)
- Add get_plans by @dlovell in [#447](https://github.com/letsql/letsql/pull/447)
- Add quickgrove udf by @hussainsultan in [#475](https://github.com/letsql/letsql/pull/475)
- Add LargeUtf8 as a DataType by @mesejo in [#462](https://github.com/letsql/letsql/pull/462)
- Add requirement for letsql-pytest by @dlovell
- Add stand alone uv + rust shell by @dlovell in [#482](https://github.com/letsql/letsql/pull/482)

#### Changed
- Update trinodb/trino docker tag to v468 by @renovate[bot] in [#421](https://github.com/letsql/letsql/pull/421)
- Update astral-sh/setup-uv action to v5 by @renovate[bot] in [#420](https://github.com/letsql/letsql/pull/420)
- Update actions/create-github-app-token action to v1.11.1 by @renovate[bot] in [#414](https://github.com/letsql/letsql/pull/414)
- Update bitnami/minio docker tag to v2024.12.18 by @renovate[bot] in [#415](https://github.com/letsql/letsql/pull/415)
- Update codecov/codecov-action action to v5.1.2 by @renovate[bot] in [#416](https://github.com/letsql/letsql/pull/416)
- Update dependency ruff to v0.8.6 by @renovate[bot] in [#417](https://github.com/letsql/letsql/pull/417)
- Update to datafusion v44 by @mesejo in [#435](https://github.com/letsql/letsql/pull/435)
- Update dependency coverage to v7.6.10 by @renovate[bot] in [#424](https://github.com/letsql/letsql/pull/424)
- Uv lock --upgrade-package jinja2 by @mesejo in [#436](https://github.com/letsql/letsql/pull/436)
- Update contributing workflow by @mesejo in [#437](https://github.com/letsql/letsql/pull/437)
- Update dependency ruff to v0.9.0 by @renovate[bot] in [#439](https://github.com/letsql/letsql/pull/439)
- Expose full SessionConfig by @mesejo in [#440](https://github.com/letsql/letsql/pull/440)
- Update dependency ruff to v0.9.1 by @renovate[bot] in [#441](https://github.com/letsql/letsql/pull/441)
- Update dependency trino to v0.332.0 by @renovate[bot] in [#449](https://github.com/letsql/letsql/pull/449)
- Update dependency ruff to v0.9.2 by @renovate[bot] in [#453](https://github.com/letsql/letsql/pull/453)
- Update dependency pre-commit to v4.1.0 by @renovate[bot] in [#463](https://github.com/letsql/letsql/pull/463)
- Update dependency codespell to v2.4.0 by @renovate[bot] in [#468](https://github.com/letsql/letsql/pull/468)
- Update codecov/codecov-action action to v5.2.0 by @renovate[bot] in [#469](https://github.com/letsql/letsql/pull/469)
- Update dependency ruff to v0.9.3 by @renovate[bot] in [#471](https://github.com/letsql/letsql/pull/471)
- Update codecov/codecov-action action to v5.3.1 by @renovate[bot] in [#472](https://github.com/letsql/letsql/pull/472)
- Enforce import order by @mesejo in [#476](https://github.com/letsql/letsql/pull/476)
- Update trinodb/trino docker tag to v469 by @renovate[bot] in [#478](https://github.com/letsql/letsql/pull/478)
- Update dependency codespell to v2.4.1 by @renovate[bot] in [#481](https://github.com/letsql/letsql/pull/481)
- Update dependency black to v25 by @renovate[bot] in [#483](https://github.com/letsql/letsql/pull/483)
- Update bitnami/minio docker tag to v2025 by @renovate[bot] in [#484](https://github.com/letsql/letsql/pull/484)
- Extend ruff select rules instead of overriding by @mesejo in [#485](https://github.com/letsql/letsql/pull/485)

#### Fixed
- Update rust crate object_store to v0.11.2 by @renovate[bot] in [#422](https://github.com/letsql/letsql/pull/422)
- Update rust crate async-trait to v0.1.84 by @renovate[bot] in [#425](https://github.com/letsql/letsql/pull/425)
- Update dependency dask to v2024.12.1 by @renovate[bot] in [#418](https://github.com/letsql/letsql/pull/418)
- Update dependency fsspec to >=2024.6.1,<2024.12.1 by @renovate[bot] in [#419](https://github.com/letsql/letsql/pull/419)
- Update rust crate async-trait to v0.1.85 by @renovate[bot] in [#432](https://github.com/letsql/letsql/pull/432)
- Update rust crate tokio to v1.43.0 by @renovate[bot] in [#438](https://github.com/letsql/letsql/pull/438)
- Invoke maturin on changes to rust by @dlovell in [#445](https://github.com/letsql/letsql/pull/445)
- Identify correct kwarg for duckdb by @dlovell in [#452](https://github.com/letsql/letsql/pull/452)
- Update dependency pyarrow to v19 by @renovate[bot] in [#454](https://github.com/letsql/letsql/pull/454)
- Update dependency structlog to v25 by @renovate[bot] in [#455](https://github.com/letsql/letsql/pull/455)
- Update dependency dask to v2025 by @renovate[bot] in [#458](https://github.com/letsql/letsql/pull/458)
- Failing docs deployment by @mesejo in [#465](https://github.com/letsql/letsql/pull/465)
- Fix dependency groups by @mesejo in [#448](https://github.com/letsql/letsql/pull/448)
- Get_storage_uncached args by @mesejo in [#466](https://github.com/letsql/letsql/pull/466)
- Update dependency attrs to v25 by @renovate[bot] in [#473](https://github.com/letsql/letsql/pull/473)
- Ensure dependencies are in sync by @mesejo in [#480](https://github.com/letsql/letsql/pull/480)
- Update for changes to uv/uv2nix by @dlovell

#### Removed
- Remove pre-register by @mesejo in [#450](https://github.com/letsql/letsql/pull/450)
- Remove warnings by @mesejo in [#457](https://github.com/letsql/letsql/pull/457)
- Remove uv.lock from git diff by @mesejo in [#467](https://github.com/letsql/letsql/pull/467)
- Remove MarkedRemoteTable by @mesejo in [#459](https://github.com/letsql/letsql/pull/459)

## [0.1.11] - 2024-12-17
### Details
Improve CI/CD, migrate to uv, update dependencies. 

#### Added
- Add reading parquet from http by @mesejo in [#370](https://github.com/letsql/letsql/pull/370)
- Add codspeed by @mesejo in [#374](https://github.com/letsql/letsql/pull/374)

#### Changed
- Update dependency ruff to v0.7.4 by @renovate[bot] in [#353](https://github.com/letsql/letsql/pull/353)
- Update codecov/codecov-action action to v5.0.2 by @renovate[bot] in [#355](https://github.com/letsql/letsql/pull/355)
- Update dependency coverage to v7.6.7 by @renovate[bot] in [#357](https://github.com/letsql/letsql/pull/357)
- Pin cargo dependencies version by @mesejo in [#358](https://github.com/letsql/letsql/pull/358)
- Update codecov/codecov-action action to v5.0.4 by @renovate[bot] in [#363](https://github.com/letsql/letsql/pull/363)
- Update codecov/codecov-action action to v5.0.7 by @renovate[bot] in [#365](https://github.com/letsql/letsql/pull/365)
- Update trinodb/trino docker tag to v465 by @renovate[bot] in [#369](https://github.com/letsql/letsql/pull/369)
- Update dependency ruff to v0.8.0 by @renovate[bot] in [#371](https://github.com/letsql/letsql/pull/371)
- Udf.agg.pandas_df: enableuse as a decorator by @dlovell in [#375](https://github.com/letsql/letsql/pull/375)
- Use bare datafusion by @mesejo in [#346](https://github.com/letsql/letsql/pull/346)
- Update dependency coverage to v7.6.8 by @renovate[bot] in [#378](https://github.com/letsql/letsql/pull/378)
- Update trinodb/trino docker tag to v466 by @renovate[bot] in [#382](https://github.com/letsql/letsql/pull/382)
- Update postgres docker tag to v17.2 by @renovate[bot] in [#377](https://github.com/letsql/letsql/pull/377)
- Update dependency ruff to v0.8.1 by @renovate[bot] in [#383](https://github.com/letsql/letsql/pull/383)
- Update dependency pytest to v8.3.4 by @renovate[bot] in [#384](https://github.com/letsql/letsql/pull/384)
- Move to uv by @mesejo in [#380](https://github.com/letsql/letsql/pull/380)
- Update trinodb/trino docker tag to v467 by @renovate[bot] in [#395](https://github.com/letsql/letsql/pull/395)
- Update dependency coverage to v7.6.9 by @renovate[bot] in [#392](https://github.com/letsql/letsql/pull/392)
- Update codecov/codecov-action action to v5.1.1 by @renovate[bot] in [#391](https://github.com/letsql/letsql/pull/391)
- Update astral-sh/setup-uv action to v4 by @renovate[bot] in [#394](https://github.com/letsql/letsql/pull/394)
- Update dependency ruff to v0.8.2 by @renovate[bot] in [#390](https://github.com/letsql/letsql/pull/390)
- Enable codspeed profiling by @mesejo in [#399](https://github.com/letsql/letsql/pull/399)
- Use python 3.12 in codspeed by @mesejo in [#400](https://github.com/letsql/letsql/pull/400)
- Update dependency trino to v0.331.0 by @renovate[bot] in [#401](https://github.com/letsql/letsql/pull/401)
- Enforce letsql as ls alias import by @mesejo in [#403](https://github.com/letsql/letsql/pull/403)
- Use cache for compiling rust by @mesejo in [#406](https://github.com/letsql/letsql/pull/406)
- Use maturin action with sccache by @mesejo in [#410](https://github.com/letsql/letsql/pull/410)
- Update dependency ruff to v0.8.3 by @renovate[bot] in [#407](https://github.com/letsql/letsql/pull/407)
- Update actions/cache action to v4 by @renovate[bot] in [#409](https://github.com/letsql/letsql/pull/409)
- Update bitnami/minio docker tag to v2024.12.13 by @renovate[bot] in [#411](https://github.com/letsql/letsql/pull/411)

#### Fixed
- Update rust crate datafusion to v43 by @renovate[bot] in [#340](https://github.com/letsql/letsql/pull/340)
- Update dependency ibis-framework to v9.5.0 by @renovate[bot] in [#324](https://github.com/letsql/letsql/pull/324)
- Pin dependencies by @renovate[bot] in [#359](https://github.com/letsql/letsql/pull/359)
- Update rust crate object_store to v0.11.1 by @renovate[bot] in [#360](https://github.com/letsql/letsql/pull/360)
- Update aws-sdk-rust monorepo to v0.101.0 by @renovate[bot] in [#361](https://github.com/letsql/letsql/pull/361)
- Update rust crate arrow-ord to v53.3.0 by @renovate[bot] in [#368](https://github.com/letsql/letsql/pull/368)
- Update rust crate arrow to v53.3.0 by @renovate[bot] in [#367](https://github.com/letsql/letsql/pull/367)
- Fix performance regression by only parsing metadata once by @dlovell in [#373](https://github.com/letsql/letsql/pull/373)
- Update rust crate url to v2.5.4 by @renovate[bot] in [#376](https://github.com/letsql/letsql/pull/376)
- Update rust crate tokio to v1.42.0 by @renovate[bot] in [#386](https://github.com/letsql/letsql/pull/386)
- Update dependency dask to v2024.12.0 by @renovate[bot] in [#387](https://github.com/letsql/letsql/pull/387)
- Dynamically generate `none_tokenized` by @dlovell in [#396](https://github.com/letsql/letsql/pull/396)
- Update rust crate prost to v0.13.4 by @renovate[bot] in [#393](https://github.com/letsql/letsql/pull/393)
- To_pyarrow_batches by @mesejo in [#398](https://github.com/letsql/letsql/pull/398)
- Update dependency datafusion to v43 by @renovate[bot] in [#408](https://github.com/letsql/letsql/pull/408)

#### Removed
- Remove xfail markers, clean warnings by @mesejo in [#385](https://github.com/letsql/letsql/pull/385)

## [0.1.10] - 2024-11-15
### Details
This release introduces UDWF and RemoteTables functionality.

#### Added
- Add test for to_pyarrow and to_pyarrow_batches by @mesejo in [#325](https://github.com/letsql/letsql/pull/325)
- Add udwf by @dlovell in [#354](https://github.com/letsql/letsql/pull/354)

#### Changed
- Reparametrize caching into storage and invalidation strategy by @dlovell in [#278](https://github.com/letsql/letsql/pull/278)
- Update trinodb/trino docker tag to v464 by @renovate[bot] in [#326](https://github.com/letsql/letsql/pull/326)
- Use vars instead of secrets by @mesejo in [#330](https://github.com/letsql/letsql/pull/330)
- Update bitnami/minio docker tag to v2024.10.29 by @renovate[bot] in [#327](https://github.com/letsql/letsql/pull/327)
- Update dependency ruff to v0.7.2 by @renovate[bot] in [#331](https://github.com/letsql/letsql/pull/331)
- Use env variables in workflows by @mesejo in [#332](https://github.com/letsql/letsql/pull/332)
- Update dependency quartodoc to ^0.7.2 || ^0.9.0 by @renovate[bot] in [#333](https://github.com/letsql/letsql/pull/333)
- Update dependency ruff to v0.7.3 by @renovate[bot] in [#338](https://github.com/letsql/letsql/pull/338)
- Update bitnami/minio docker tag to v2024.11.7 by @renovate[bot] in [#337](https://github.com/letsql/letsql/pull/337)
- Udate python version in pyproject by @mesejo in [#351](https://github.com/letsql/letsql/pull/351)
- Update dependency coverage to v7.6.5 by @renovate[bot] in [#349](https://github.com/letsql/letsql/pull/349)
- Update codecov/codecov-action action to v5 by @renovate[bot] in [#350](https://github.com/letsql/letsql/pull/350)
- Update postgres docker tag to v17.1 by @renovate[bot] in [#352](https://github.com/letsql/letsql/pull/352)

#### Fixed
- Update dependency pyarrow to v18 by @renovate[bot] in [#319](https://github.com/letsql/letsql/pull/319)
- Update dependency ibis-framework to v9.4.0 by @renovate[bot] in [#145](https://github.com/letsql/letsql/pull/145)
- Update dependency connectorx to v0.4.0 by @renovate[bot] in [#334](https://github.com/letsql/letsql/pull/334)
- RemoteTable bug by @mesejo in [#335](https://github.com/letsql/letsql/pull/335)

## [0.1.9] - 2024-10-30
### Details
Fix dependencies issues (adbc-driver-postgresql not installed) in release of 0.1.8

#### Changed
- Make git indifferent to changes in use nix/flake by @dlovell in [#305](https://github.com/letsql/letsql/pull/305)
- Update dependency ruff to v0.7.1 by @renovate[bot] in [#311](https://github.com/letsql/letsql/pull/311)
- Ci check for proper package installation by @mesejo in [#318](https://github.com/letsql/letsql/pull/318)
- Check proper installation of examples extras by @mesejo in [#320](https://github.com/letsql/letsql/pull/320)
- Use letsql execute/to_pyarrow/to_pyarrow_batches by @mesejo in [#316](https://github.com/letsql/letsql/pull/316)
- Update dependency pytest-cov to v6 by @renovate[bot] in [#322](https://github.com/letsql/letsql/pull/322)
- Update trinodb/trino docker tag to v463 by @renovate[bot] in [#321](https://github.com/letsql/letsql/pull/321)

#### Fixed
- Update dependency snowflake-connector-python to v3.12.3 [security] by @renovate[bot] in [#312](https://github.com/letsql/letsql/pull/312)
- Synchronize dependencies by @dlovell in [#317](https://github.com/letsql/letsql/pull/317)

## [0.1.8] - 2024-10-24
### Details
Some major changes were introduced in this version the most important removing the need for registering expressions
for execution, updating to datafusion 42, as well as removing heavy rust dependencies such as candle. 

#### Changed
- Update dependency ruff to v0.6.4 by @renovate[bot] in [#258](https://github.com/letsql/letsql/pull/258)
- Update changelog command by @mesejo in [#259](https://github.com/letsql/letsql/pull/259)
- Update dependency ruff to v0.6.5 by @renovate[bot] in [#265](https://github.com/letsql/letsql/pull/265)
- Update actions/create-github-app-token action to v1.11.0 by @renovate[bot] in [#263](https://github.com/letsql/letsql/pull/263)
- Update dependency ruff to v0.6.8 by @renovate[bot] in [#273](https://github.com/letsql/letsql/pull/273)
- Disable test_examples temporarily by @mesejo in [#284](https://github.com/letsql/letsql/pull/284)
- Update dependency coverage to v7.6.3 by @renovate[bot] in [#283](https://github.com/letsql/letsql/pull/283)
- Update dependency ruff to v0.6.9 by @renovate[bot] in [#285](https://github.com/letsql/letsql/pull/285)
- Update dependency black to v24.10.0 by @renovate[bot] in [#287](https://github.com/letsql/letsql/pull/287)
- Update codecov/codecov-action action to v4.6.0 by @renovate[bot] in [#286](https://github.com/letsql/letsql/pull/286)
- Update to datafusion v42 by @mesejo in [#293](https://github.com/letsql/letsql/pull/293)
- Update dependency pre-commit to v4 by @renovate[bot] in [#291](https://github.com/letsql/letsql/pull/291)
- Update tests and workflows by @mesejo in [#299](https://github.com/letsql/letsql/pull/299)
- Only run ruff on repo files by @dlovell in [#301](https://github.com/letsql/letsql/pull/301)
- Set postgres env vars by @mesejo in [#303](https://github.com/letsql/letsql/pull/303)
- Update dependency ruff to v0.7.0 by @renovate[bot] in [#302](https://github.com/letsql/letsql/pull/302)

#### Fixed
- Fix pre-release workflow by @mesejo in [#257](https://github.com/letsql/letsql/pull/257)
- Update dependency fsspec to v2024.9.0 by @renovate[bot] in [#255](https://github.com/letsql/letsql/pull/255)
- Update dependency datafusion to v40 by @renovate[bot] in [#226](https://github.com/letsql/letsql/pull/226)
- Update rust crate arrow-ord to v53 by @renovate[bot] in [#251](https://github.com/letsql/letsql/pull/251)
- Enable build on macos by @dlovell in [#260](https://github.com/letsql/letsql/pull/260)
- Enable build on macos by @dlovell in [#262](https://github.com/letsql/letsql/pull/262)
- Update rust crate datafusion-common to v42 by @renovate[bot] in [#269](https://github.com/letsql/letsql/pull/269)
- Fix `nix run` issues re SSL and macos temp user dirs by @dlovell
- Fix `nix run` issues re IPYTHONDIR by @dlovell in [#264](https://github.com/letsql/letsql/pull/264)
- Docs deployment by @mesejo in [#294](https://github.com/letsql/letsql/pull/294)

#### Removed
- Remove the requirement of table registration for expr execution by @dlovell in [#209](https://github.com/letsql/letsql/pull/209)
- Remove segment_anything by @mesejo in [#295](https://github.com/letsql/letsql/pull/295)
- Remove tensor functions by @mesejo in [#297](https://github.com/letsql/letsql/pull/297)

## [0.1.7] - 2024-09-05
### Details
In this release, the segment_anything function has been refactored and cleaned up for improved performance and maintainability. 
The output of segment_anything has also been modified to return the mask and iou_score. 
Additionally, support for reading CSV files from HTTP sources has been added, along with basic S3 support, enhancing the data ingestion capabilities of the project.

#### Changed
- Update dependency ruff to v0.6.3 by @renovate[bot] in [#242](https://github.com/letsql/letsql/pull/242)
- Refactor and clean segment anything function by @mesejo in [#243](https://github.com/letsql/letsql/pull/243)
- Reading from csv in HTTP, add basic s3 support by @mesejo in [#230](https://github.com/letsql/letsql/pull/230)
- Change output of segment_anything to mask and iou_score by @mesejo in [#244](https://github.com/letsql/letsql/pull/244)
- Bump quinn-proto from 0.11.6 to 0.11.8 by @dependabot[bot] in [#249](https://github.com/letsql/letsql/pull/249)
- Update actions/create-github-app-token action to v1.10.4 by @renovate[bot] in [#253](https://github.com/letsql/letsql/pull/253)
- Bump cryptography from 43.0.0 to 43.0.1 by @dependabot[bot] in [#254](https://github.com/letsql/letsql/pull/254)

#### Fixed
- Fix typo in README by @mesejo in [#241](https://github.com/letsql/letsql/pull/241)
- Update rust crate arrow to v53 by @renovate[bot] in [#250](https://github.com/letsql/letsql/pull/250)

## [0.1.6] - 2024-08-29
### Details
This update includes new workflows for testing Snowflake and S3, a dependency update for ruff, 
and several fixes addressing PyPI release issues, in-memory table registration, and Dask version compatibility.

#### Added
- Add workflow for testing snowflake by @mesejo in [#233](https://github.com/letsql/letsql/pull/233)
- Add ci workflow for testing s3 by @mesejo in [#235](https://github.com/letsql/letsql/pull/235)

#### Changed
- Update dependency ruff to v0.6.2 by @renovate[bot] in [#229](https://github.com/letsql/letsql/pull/229)

#### Fixed
- Issues with release to pypi by @mesejo in [#228](https://github.com/letsql/letsql/pull/228)
- Registration of in-memory tables by @mesejo in [#232](https://github.com/letsql/letsql/pull/232)
- Improve snowflake workflow by @mesejo in [#234](https://github.com/letsql/letsql/pull/234)
- Checkout PR ref by @mesejo in [#236](https://github.com/letsql/letsql/pull/236)
- Fix dask version by @mesejo in [#237](https://github.com/letsql/letsql/pull/237)

## [0.1.5] - 2024-08-21
### Details
The library has seen a lot of active development, with numerous new features and improvements added in various pull requests:
- New functionality, such as a pyarrow-based UDAF, postgres and sqlite readers, image/array manipulation functions, 
and xgboost prediction functions, have been added.
- Existing functionality has been enhanced by wrapping ibis backends, updating dependencies, and improving the build/testing process.
- Numerous dependency updates have been made to keep the library up-to-date.
- Some bug fixes and stability improvements have been implemented as well.


#### Added
- Add pyarrow udaf based on PyAggregator by @mesejo in [#108](https://github.com/letsql/letsql/pull/108)
- Add unit tests based on workflow diagram by @mesejo in [#110](https://github.com/letsql/letsql/pull/110)
- Add postgres read_parquet by @mesejo in [#118](https://github.com/letsql/letsql/pull/118)
- Add wrapper for snowflake backend by @mesejo in [#119](https://github.com/letsql/letsql/pull/119)
- Add read_sqlite and read_postgres by @mesejo in [#120](https://github.com/letsql/letsql/pull/120)
- Add ibis udf and model registration method by @hussainsultan in [#182](https://github.com/letsql/letsql/pull/182)
- Add udf signature and return a partial with model_name by @hussainsultan in [#195](https://github.com/letsql/letsql/pull/195)
- Add image and array manipulation functions by @mesejo in [#181](https://github.com/letsql/letsql/pull/181)
- Add example predict_xgb.py by @dlovell in [#213](https://github.com/letsql/letsql/pull/213)
- Add connectors for using environment variables or fixed examples server by @dlovell in [#217](https://github.com/letsql/letsql/pull/217)
- Add workflow for testing library only dependencies by @mesejo in [#223](https://github.com/letsql/letsql/pull/223)
- Add duckdb and xgboost as dependencies for examples by @mesejo in [#216](https://github.com/letsql/letsql/pull/216)

#### Changed
- Wrap ibis backends by @mesejo in [#115](https://github.com/letsql/letsql/pull/115)
- Unpin pyarrow version by @mesejo in [#121](https://github.com/letsql/letsql/pull/121)
- Update README by @mesejo in [#125](https://github.com/letsql/letsql/pull/125)
- Use options.backend as ParquetCacheStorage's default backend by @mesejo in [#123](https://github.com/letsql/letsql/pull/123)
- Change to publish on release by @mesejo in [#122](https://github.com/letsql/letsql/pull/122)
- Configure Renovate by @renovate[bot] in [#124](https://github.com/letsql/letsql/pull/124)
- Update dependency black to v24 [security] by @renovate[bot] in [#126](https://github.com/letsql/letsql/pull/126)
- Update dependency pure-eval to v0.2.3 by @renovate[bot] in [#130](https://github.com/letsql/letsql/pull/130)
- Update dependency blackdoc to v0.3.9 by @renovate[bot] in [#128](https://github.com/letsql/letsql/pull/128)
- Update dependency pytest to v7.4.4 by @renovate[bot] in [#131](https://github.com/letsql/letsql/pull/131)
- Update actions/create-github-app-token action to v1.10.3 by @renovate[bot] in [#127](https://github.com/letsql/letsql/pull/127)
- Update dependency connectorx to v0.3.3 by @renovate[bot] in [#129](https://github.com/letsql/letsql/pull/129)
- Update dependency snowflake/snowflake-connector-python to v3.11.0 by @renovate[bot] in [#141](https://github.com/letsql/letsql/pull/141)
- Update dependency importlib-metadata to v8.1.0 by @renovate[bot] in [#139](https://github.com/letsql/letsql/pull/139)
- Update dependency ruff to v0.5.4 by @renovate[bot] in [#133](https://github.com/letsql/letsql/pull/133)
- Update dependency black to v24.4.2 by @renovate[bot] in [#136](https://github.com/letsql/letsql/pull/136)
- Update dependency sqlalchemy to v2.0.31 by @renovate[bot] in [#134](https://github.com/letsql/letsql/pull/134)
- Update codecov/codecov-action action to v4.5.0 by @renovate[bot] in [#135](https://github.com/letsql/letsql/pull/135)
- Update dependency codespell to v2.3.0 by @renovate[bot] in [#137](https://github.com/letsql/letsql/pull/137)
- Update dependency coverage to v7.6.0 by @renovate[bot] in [#138](https://github.com/letsql/letsql/pull/138)
- Update dependency sqlglot to v23.17.0 by @renovate[bot] in [#142](https://github.com/letsql/letsql/pull/142)
- Update dependency pre-commit to v3.7.1 by @renovate[bot] in [#140](https://github.com/letsql/letsql/pull/140)
- Update dependency structlog to v24.4.0 by @renovate[bot] in [#143](https://github.com/letsql/letsql/pull/143)
- Update actions/checkout action to v4 by @renovate[bot] in [#148](https://github.com/letsql/letsql/pull/148)
- Update actions/setup-python action to v5 by @renovate[bot] in [#149](https://github.com/letsql/letsql/pull/149)
- Update dependency datafusion/datafusion to v39 by @renovate[bot] in [#150](https://github.com/letsql/letsql/pull/150)
- Update dependency numpy to v2 by @renovate[bot] in [#152](https://github.com/letsql/letsql/pull/152)
- Update dependency duckb/duckdb to v1 by @renovate[bot] in [#151](https://github.com/letsql/letsql/pull/151)
- Update dependency pyarrow to v17 by @renovate[bot] in [#153](https://github.com/letsql/letsql/pull/153)
- Disable pip_requirements manager by @mesejo in [#163](https://github.com/letsql/letsql/pull/163)
- Update dependency pytest-cov to v5 by @renovate[bot] in [#159](https://github.com/letsql/letsql/pull/159)
- Update extractions/setup-just action to v2 by @renovate[bot] in [#161](https://github.com/letsql/letsql/pull/161)
- Update github artifact actions to v4 by @renovate[bot] in [#162](https://github.com/letsql/letsql/pull/162)
- Range for datafusion-common by @renovate[bot] in [#166](https://github.com/letsql/letsql/pull/166)
- Update dependency pytest to v8 by @renovate[bot] in [#158](https://github.com/letsql/letsql/pull/158)
- Update dependencies ranges by @mesejo in [#172](https://github.com/letsql/letsql/pull/172)
- Enable plugin development for backends by @mesejo in [#132](https://github.com/letsql/letsql/pull/132)
- Include pre-commit dependencies in renovatebot scan by @mesejo in [#176](https://github.com/letsql/letsql/pull/176)
- Update dependency ruff to v0.5.5 by @renovate[bot] in [#174](https://github.com/letsql/letsql/pull/174)
- Bump object_store from 0.10.1 to 0.10.2 by @dependabot[bot] in [#175](https://github.com/letsql/letsql/pull/175)
- Update dependency pre-commit to v3.8.0 by @renovate[bot] in [#178](https://github.com/letsql/letsql/pull/178)
- Lock file maintenance, update Cargo TOML by @renovate[bot] in [#179](https://github.com/letsql/letsql/pull/179)
- Refactor flake by @dlovell in [#180](https://github.com/letsql/letsql/pull/180)
- Use poetry2nix overlays by @dlovell
- Enable editable install by @dlovell
- Update dependency ruff to v0.5.6 by @renovate[bot] in [#183](https://github.com/letsql/letsql/pull/183)
- Update dependency coverage to v7.6.1 by @renovate[bot] in [#187](https://github.com/letsql/letsql/pull/187)
- Lock file maintenance by @renovate[bot] in [#188](https://github.com/letsql/letsql/pull/188)
- Collapse ifs by @dlovell
- Enable `nix run` to drop into an ipython shell by @dlovell
- Make key_prefix settable in config/CacheStorage by @dlovell in [#196](https://github.com/letsql/letsql/pull/196)
- Update dependency ruff to v0.5.7 by @renovate[bot] in [#197](https://github.com/letsql/letsql/pull/197)
- Bump aiohttp from 3.9.5 to 3.10.2 by @dependabot[bot] in [#212](https://github.com/letsql/letsql/pull/212)
- Lock file maintenance by @renovate[bot] in [#207](https://github.com/letsql/letsql/pull/207)
- Return wrapper with model_name partialized by @hussainsultan
- Update links to data files by @mesejo in [#214](https://github.com/letsql/letsql/pull/214)
- Update dependency ruff to v0.6.0 by @renovate[bot] in [#215](https://github.com/letsql/letsql/pull/215)
- Update gbdt-rs repo url by @mesejo in [#220](https://github.com/letsql/letsql/pull/220)
- Make gbdt-rs dependency unambiguous by @mesejo in [#222](https://github.com/letsql/letsql/pull/222)
- Use postgres.connect_examples() and TemporaryDirectory by @mesejo in [#219](https://github.com/letsql/letsql/pull/219)
- Update dependency ruff to v0.6.1 by @renovate[bot] in [#218](https://github.com/letsql/letsql/pull/218)

#### Fixed
- Register cache tables when executing to_pyarrow by @mesejo in [#114](https://github.com/letsql/letsql/pull/114)
- Update dependency fsspec to v2024.6.1 by @renovate[bot] in [#144](https://github.com/letsql/letsql/pull/144)
- Update rust crate pyo3 to 0.21 by @renovate[bot] in [#146](https://github.com/letsql/letsql/pull/146)
- Update tokio-prost monorepo to 0.13.1 by @renovate[bot] in [#147](https://github.com/letsql/letsql/pull/147)
- Update rust crate datafusion range to v40 by @renovate[bot] in [#165](https://github.com/letsql/letsql/pull/165)
- Update rust crate datafusion-* to v40 by @renovate[bot] in [#167](https://github.com/letsql/letsql/pull/167)
- Widen dependency dask range to v2024 by @renovate[bot] in [#164](https://github.com/letsql/letsql/pull/164)
- Enable build on macos by @dlovell
- Conditionally include libiconv in maturinOverride by @dlovell
- Update dependency attrs to v24 by @renovate[bot] in [#185](https://github.com/letsql/letsql/pull/185)
- Return proper type in get_log_path by @dlovell
- Use pandas backend in SourceStorage by @mesejo
- Update rust crate datafusion to v41 by @renovate[bot] in [#203](https://github.com/letsql/letsql/pull/203)

#### Removed
- Remove warnings and deprecated palmerpenguins package by @mesejo in [#113](https://github.com/letsql/letsql/pull/113)
- Remove  so that the udf keeps its metadata by @hussainsultan in [#198](https://github.com/letsql/letsql/pull/198)

## New Contributors
* @renovate[bot] made their first contribution in [#218](https://github.com/letsql/letsql/pull/218)
* @dependabot[bot] made their first contribution in [#212](https://github.com/letsql/letsql/pull/212)

## [0.1.4] - 2024-07-02
### Details
#### Changed
- Api letsql api methods by @mesejo in [#105](https://github.com/letsql/letsql/pull/105)
- Prepare for release 0.1.4 by @mesejo in [#107](https://github.com/letsql/letsql/pull/107)
- 0.1.4 by @mesejo in [#109](https://github.com/letsql/letsql/pull/109)

## [0.1.3] - 2024-06-24
### Details
#### Added
- Add docker start to ci-test by @mesejo
- Poetry: add poetry checks to .pre-commit-config.yaml by @dlovell
- Add source cache by default by @mesejo
- Test_cache: add test_parquet_cache_storage by @dlovell
- Add rust files by @dlovell
- Add new cases to DataFusionBackend.register by @dlovell
- Add client tests for new register types by @dlovell
- Add faster function for CachedNode removal by @mesejo
- Add optimizations for predict_xgb in datafusion by @mesejo in [#16](https://github.com/letsql/letsql/pull/16)
- Lint: add args to poetry pre-commit invocation by @dlovell in [#20](https://github.com/letsql/letsql/pull/20)
- Add TableProvider for ibis Table by @mesejo in [#21](https://github.com/letsql/letsql/pull/21)
- Add filter pushdown for ibis.Table TableProvider by @mesejo in [#24](https://github.com/letsql/letsql/pull/24)
- Add .sql implementation by @mesejo in [#28](https://github.com/letsql/letsql/pull/28)
- Add automatic testing for examples dir by @mesejo in [#45](https://github.com/letsql/letsql/pull/45)
- Add docs by @mesejo in [#51](https://github.com/letsql/letsql/pull/51)
- Add better snowflake caching by @dlovell in [#49](https://github.com/letsql/letsql/pull/49)
- Add docs-preview workflow by @mesejo in [#54](https://github.com/letsql/letsql/pull/54)
- Add missing extras to poetry install in docs workflow by @mesejo in [#58](https://github.com/letsql/letsql/pull/58)
- Add start of services to workflow by @mesejo in [#59](https://github.com/letsql/letsql/pull/59)
- Add docs deploy workflow by @mesejo in [#55](https://github.com/letsql/letsql/pull/55)
- Add array functions by @mesejo in [#60](https://github.com/letsql/letsql/pull/60)
- Add registering of arbitrary expressions by @mesejo in [#64](https://github.com/letsql/letsql/pull/64)
- Add generic functions by @mesejo in [#66](https://github.com/letsql/letsql/pull/66)
- Add hashing of duckdb parquet files by @mesejo in [#67](https://github.com/letsql/letsql/pull/67)
- Add numeric functions by @mesejo in [#80](https://github.com/letsql/letsql/pull/80)
- Add `ls` accessor for Expr by @dlovell in [#81](https://github.com/letsql/letsql/pull/81)
- Add greatest and least functions by @mesejo in [#98](https://github.com/letsql/letsql/pull/98)
- Add temporal functions by @mesejo in [#99](https://github.com/letsql/letsql/pull/99)
- Add StructColumn and StructField ops by @mesejo in [#102](https://github.com/letsql/letsql/pull/102)
- Add SnapshotStorage by @dlovell in [#103](https://github.com/letsql/letsql/pull/103)

#### Changed
- Improve performance and ux of predict_xgb by @mesejo
- Improve performance and ux of predict_xgb by @mesejo in [#8](https://github.com/letsql/letsql/pull/8)
- Fetch only the required features for the model by @mesejo
- Fetch only the required features for the model by @mesejo in [#9](https://github.com/letsql/letsql/pull/9)
- Organize the letsql package by @mesejo
- Lint by @dlovell
- Define CacheStorage with deterministic hashing for keys by @mesejo
- Define KEY_PREFIX to identify letsql cache by @dlovell
- Conftest: define expected_tables, enforce test fixture table list by @dlovell
- Lint by @dlovell
- Update poetry.lock by @dlovell
- Enable registration of pyarrow.RecordBatchReader and ir.Expr by @mesejo in [#13](https://github.com/letsql/letsql/pull/13)
- Update CONTRIBUTING.md with instructions to run Postgres by @mesejo
- Register more dask normalize_token types by @dlovell in [#17](https://github.com/letsql/letsql/pull/17)
- Enable flake to work on both linux and macos by @dlovell in [#18](https://github.com/letsql/letsql/pull/18)
- Clean up development and ci/cd workflows by @mesejo in [#19](https://github.com/letsql/letsql/pull/19)
- Temporal readme by @mesejo
- Publish test coverage by @mesejo in [#31](https://github.com/letsql/letsql/pull/31)
- Update project files README, CHANGELOG and pyproject.toml by @mesejo in [#30](https://github.com/letsql/letsql/pull/30)
- Expose TableProvider trait in Python by @mesejo in [#29](https://github.com/letsql/letsql/pull/29)
- Clear warnings, bump up datafusion version to 37.1.0 by @mesejo in [#33](https://github.com/letsql/letsql/pull/33)
- Update ibis version by @mesejo in [#34](https://github.com/letsql/letsql/pull/34)
- Xgboost  is being deprecated by @hussainsultan in [#40](https://github.com/letsql/letsql/pull/40)
- Drop connection handling by @mesejo in [#36](https://github.com/letsql/letsql/pull/36)
- Refactor _register_and_transform_cache_tables by @mesejo in [#44](https://github.com/letsql/letsql/pull/44)
- Improve postgres table caching / cache invalidation by @dlovell in [#47](https://github.com/letsql/letsql/pull/47)
- Make engines optional extras by @dlovell in [#50](https://github.com/letsql/letsql/pull/50)
- SourceStorage: special case for cross-source caching by @dlovell in [#63](https://github.com/letsql/letsql/pull/63)
- Problem with multi-engine execution by @mesejo in [#70](https://github.com/letsql/letsql/pull/70)
- Clean test_execute and move tests from test_isolated_execution by @mesejo in [#79](https://github.com/letsql/letsql/pull/79)
- Move cache related tests to test_cache.py by @mesejo in [#88](https://github.com/letsql/letsql/pull/88)
- Give ParquetCacheStorage a default path by @dlovell in [#92](https://github.com/letsql/letsql/pull/92)
- Update to datafusion version 39.0.0 by @mesejo in [#97](https://github.com/letsql/letsql/pull/97)
- Make cache default path configurable by @mesejo in [#101](https://github.com/letsql/letsql/pull/101)
- V0.1.3 by @mesejo in [#106](https://github.com/letsql/letsql/pull/106)

#### Fixed
- Filter bug solved by @mesejo
- Set stable ibis dependency by @mesejo
- Failing ci by @mesejo
- Pyproject: specify rev when using git ref, don't use git@github.com by @dlovell
- Pyproject: make pyarrow,datafusion core dependencies by @dlovell
- Run `poetry lock --no-update` by @dlovell
- Use _load_into_cache in _put by @mesejo
- _cached: special case for name == "datafusion" by @dlovell
- ParquetCacheStorage: properly create cache dir by @dlovell
- Local cache with parquet storage by @mesejo
- Fix mac build with missing source files by @hussainsultan
- Allow for multiple execution of letsql tables by @mesejo in [#41](https://github.com/letsql/letsql/pull/41)
- Fix import order using ruff by @mesejo in [#37](https://github.com/letsql/letsql/pull/37)
- Mismatched table names causing table not found error by @mesejo in [#43](https://github.com/letsql/letsql/pull/43)
- Ensure nonnull-ability of columns works by @dlovell in [#53](https://github.com/letsql/letsql/pull/53)
- Explicitly install poetry-plugin-export per warning message by @dlovell in [#61](https://github.com/letsql/letsql/pull/61)
- Update make_native_op to replace tables by @mesejo in [#75](https://github.com/letsql/letsql/pull/75)
- Normalize_memory_databasetable: incrementally tokenize RecordBatchs by @dlovell in [#73](https://github.com/letsql/letsql/pull/73)
- Cannot create table by @mesejo in [#74](https://github.com/letsql/letsql/pull/74)
- Handle case of table names during con.register by @mesejo in [#77](https://github.com/letsql/letsql/pull/77)
- Use sqlglot to generate escaped name string by @dlovell in [#85](https://github.com/letsql/letsql/pull/85)
- Register table on caching nodes by @mesejo in [#87](https://github.com/letsql/letsql/pull/87)
- Ensure snowflake tables have their Namespace bound on creation by @dlovell in [#91](https://github.com/letsql/letsql/pull/91)
- Change name of parameter in replace_table function by @mesejo in [#94](https://github.com/letsql/letsql/pull/94)
- Return native_dts, not sources by @dlovell in [#95](https://github.com/letsql/letsql/pull/95)
- Displace offsets in TimestampBucket by @mesejo in [#104](https://github.com/letsql/letsql/pull/104)

#### Removed
- Pyproject: remove redundant and conflicting dependency specifications by @dlovell
- Remove macos test suite by @mesejo
- Remove optimizer.py by @mesejo in [#14](https://github.com/letsql/letsql/pull/14)
- Remove redundant item setting _sources on registering the cache nodes by @mesejo in [#90](https://github.com/letsql/letsql/pull/90)

## [0.1.2.post] - 2024-02-01
### Details
#### Added
- Add missing dependencies by @mesejo

## [0.1.2] - 2024-02-01
### Details
#### Added
- Add CONTRIBUTING.md
- Address problems with schema
- Nix: add flake.nix and related files by @dlovell
- Add db package for showing predict udf working by @mesejo
- Add db package for showing predict udf working by @mesejo in [#1](https://github.com/letsql/letsql/pull/1)

#### Removed
- Remove xgboost as dependency by @mesejo

## [0.1.1] - 2023-11-09
### Details
#### Added
- Add register and client functions
- Add testing of api
- Add isnan/isinf and fix offset
- Add udf support
- Add new string ops, remove typo

#### Changed
- Test array, temporal, string and udf
- Start adding wrapper
- Prepare for release

