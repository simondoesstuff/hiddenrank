set default-list := true
set dotenv-load := true

alias i := install
install:
	env -u PYTHONPATH uv sync

alias t := test
test *args:
	just typecheck && echo ''
	env -u PYTHONPATH uv run python -m pytest {{args}}

typecheck path='tests':
	env -u PYTHONPATH uv run basedpyright {{path}}
