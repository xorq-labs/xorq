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
