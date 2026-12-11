# Junkyard Biomimicry. `make e2e` is the main test: every example, steps 0-3, the report and the showcase.
.PHONY: setup lint test schemas privacy e2e e2e-check site film ci clean

setup:
	uv sync
	uv run playwright install chromium

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

schemas:
	uv run jy-bio schemas

privacy:
	uv run jy-bio privacy-check

# Steps 0-3 and the viewer build on every example in examples/.
e2e:
	uv run python -m biomimicry.e2e --out build/e2e

# The same, plus the headless viewer checks (offline, console, numbers, badges, tour) with screenshots.
e2e-check:
	uv run python -m biomimicry.e2e --out build/e2e --check

# The folder published on GitHub Pages: an index and one showcase per project.
site:
	uv run python -m biomimicry.e2e --out build/e2e --check --site site

film:
	uv run python -m biomimicry.e2e --out build/e2e --check --film --site site

ci: lint
	uv run jy-bio schemas --check
	uv run jy-bio privacy-check
	uv run jy-bio data leak-check
	uv run pytest
	$(MAKE) e2e-check

clean:
	rm -rf build
