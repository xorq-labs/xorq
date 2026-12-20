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
    # (microsoft/mssql-docker#974, #977), and restart: on-failure does not
    # cover a crash during the first `up --wait`: so retry once, by hand.
    if ! docker compose up --wait --pull missing mssql; then
        echo "::warning::mssql did not become healthy; its logs follow, then one retry" >&2
        docker compose logs mssql >&2 || true
        docker compose rm -sf mssql
        docker compose up --wait --pull missing mssql
    fi
    # single quotes: the container's shell expands the password, not this one
    docker compose exec -T mssql sh -c \
        '/opt/mssql-tools18/bin/sqlcmd -C -b -I -S localhost -U sa -P "$MSSQL_SA_PASSWORD" -i /schema/mssql.sql'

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
