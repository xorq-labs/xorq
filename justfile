# list justfile recipes
default:
    just --list

# clean untracked files
clean:
    git clean -fdx -e 'ci/ibis-testing-data'

# format code
fmt:
    black .
    blackdoc .
    ruff --fix .

# lint code
lint:
    black -q . --check
    ruff .

# download testing data
download-data owner="ibis-project" repo="testing-data" rev="master":
    #!/usr/bin/env bash
    outdir="{{ justfile_directory() }}/ci/ibis-testing-data"
    rm -rf "$outdir"
    url="https://github.com/{{ owner }}/{{ repo }}"

    args=("$url")
    if [ "{{ rev }}" = "master" ]; then
        # name the branch: a repository whose default branch is not master
        # would otherwise clone that one
        args+=("--depth" "1" "--branch" "master")
    fi

    args+=("$outdir")
    git clone "${args[@]}"

    if [ "{{ rev }}" != "master" ]; then
        git -C "${outdir}" checkout "{{ rev }}"
    fi

# start backends using docker compose; no arguments starts all backends
up *backends:
    docker compose up --build --wait {{ backends }}

# start backends in CI: no rebuild, pull only missing images
up-ci *backends:
    docker compose up --wait --pull missing {{ backends }}

# start SQL Server 2025 alone (one logged retry) and load the testing data into ibis_testing
up-mssql:
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{ justfile_directory() }}"
    if [ ! -d ci/ibis-testing-data/csv ]; then
        echo "ci/ibis-testing-data/csv is missing: run 'just download-data' first" >&2
        exit 1
    fi
    # The 2025 image crashes during startup on a few percent of starts
    # (microsoft/mssql-docker#974, #977; on a 48-core host beside a second
    # engine, 5 of 21 starts, twice in a row once), and restart: on-failure
    # does not cover a crash during the first `up --wait`: so start it up to
    # three times, logging each failure.
    for attempt in 1 2 3; do
        if docker compose up --wait --pull missing mssql; then
            break
        fi
        echo "::warning::mssql did not become healthy (attempt $attempt of 3); its logs follow" >&2
        docker compose logs mssql >&2 || true
        docker compose rm -sf mssql
        if [ "$attempt" = 3 ]; then
            exit 1
        fi
    done
    # Healthy means the engine answers SELECT 1, not that its startup work
    # (recovery and script upgrade of the system databases) is done: DDL run
    # before that can deadlock with it (Msg 1205 on CREATE DATABASE). Wait for
    # every database to be online and for the errorlog's "Recovery is
    # complete", which the engine writes once that work has finished.
    sqlcmd() {
        # single quotes: the container's shell expands the password, not this one
        docker compose exec -T mssql sh -c \
            '/opt/mssql-tools18/bin/sqlcmd -C -b -I -S localhost -U sa -P "$MSSQL_SA_PASSWORD" "$@"' sqlcmd "$@"
    }
    ready=
    for _ in $(seq 1 90); do
        # grep without -q reads all the logs: under pipefail, -q exiting
        # early would fail the pipeline with SIGPIPE
        if docker compose logs mssql 2>/dev/null | grep "Recovery is complete" >/dev/null &&
            [ "$(sqlcmd -h -1 -W -Q "SET NOCOUNT ON; SELECT COUNT(*) FROM sys.databases WHERE state_desc <> 'ONLINE'" 2>/dev/null)" = 0 ]; then
            ready=1
            break
        fi
        sleep 1
    done
    if [ -z "$ready" ]; then
        echo "mssql did not finish its startup work in 90 s; its logs follow" >&2
        docker compose logs mssql >&2 || true
        exit 1
    fi
    # The load is rerunnable, so a deadlock victim (Msg 1205) is retried, up
    # to twice; any other error fails at once.
    for attempt in 1 2 3; do
        if out=$(sqlcmd -i /schema/mssql.sql 2>&1); then
            echo "$out"
            exit 0
        fi
        echo "$out" >&2
        if [ "$attempt" = 3 ] || ! grep -q "Msg 1205," <<<"$out"; then
            exit 1
        fi
        echo "::warning::loading the mssql testing data was chosen as a deadlock victim (Msg 1205); retrying (attempt $attempt failed)" >&2
        sleep 5
    done

# generate API documentation
docs-apigen *args:
    cd docs && uv run --no-sync quartodoc interlinks
    uv run --no-sync quartodoc build {{ args }} --config docs/_quarto.yml
    uv run --no-sync python docs/generate_cli_reference.py
    uv run --no-sync python docs/generate_llms_txt.py

# rebuild docs/theme/footer.html from xorq.dev's shared footer (needs gh access to xorq-website)
docs-sync-footer *args:
    uv run --no-sync python docs/sync_site_footer.py {{ args }}

# redraw the docs' social preview cards (needs Chromium; pass --browser PATH if not on PATH)
docs-og-cards *args:
    uv run --no-sync python docs/generate_og_cards.py {{ args }}

# build documentation
docs-render:
    uv run --no-sync quarto render docs

# lint documentation (vale, lychee, quarto, pymarkdown, frontmatter, orphans)
docs-lint *args:
    uv run --no-sync bash docs/lint.sh {{ args }}

# lint documentation and check external URLs (slow, ~5 min)
docs-lint-external:
    uv run --no-sync bash docs/lint.sh --external

# deploy docs to netlify
docs-deploy:
    uv run --no-sync quarto publish --no-prompt --no-browser --no-render netlify docs

# run the entire docs build pipeline
docs-build-all:
    just docs-apigen --verbose
    just docs-render
