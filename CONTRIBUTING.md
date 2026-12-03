# Contributing to healpix-analyse

Thank you for your interest in contributing. GRID4EARTH development is primarily supported by
ESA-funded activities, and external contributions are welcome.

## How to contribute

- Report bugs or request features through
  [GitHub Issues](https://github.com/GRID4EARTH/healpix-analyse/issues).
- For non-trivial changes, open an
  [issue](https://github.com/GRID4EARTH/healpix-analyse/issues/new) before starting work so the
  approach can be discussed with the maintainers.
- Fork the repository and create a focused feature branch for each change.
- Add or update tests and documentation where appropriate.
- Open a pull request with a clear title and description, and link the related issue.

See [`DEVELOPMENT.md`](DEVELOPMENT.md) for the branch model and the workflow for changes that
span multiple GRID4EARTH repositories.

## Pull request guidelines

- Keep commits focused and descriptive.
- Run the relevant tests and documentation build before submitting.
- Document temporary dependencies on unreleased branches in the pull request.
- Respond to review feedback and keep the pull request focused on its stated purpose.

## Code of Conduct

All contributors should respect the
[Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/version/2/1/code_of_conduct/).

## License

The project is licensed under the [Apache License 2.0](LICENSE). By contributing, you agree that
your contributions will be licensed under the same terms.

## Formatting and linting

The repository uses [pre-commit](https://pre-commit.com) (configuration in
`.pre-commit-config.yaml`): ruff, black, blackdoc, prettier, taplo, typos,
nbstripout, action-validator and zizmor. The same hooks run in CI on every
pull request.

```bash
pip install pre-commit
pre-commit install          # run the hooks at every commit
pre-commit run --all-files  # run them once on the whole repository
```

The commit that applied black to the whole repository is listed in
`.git-blame-ignore-revs`; to skip it in `git blame`:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

The notebooks of `Notebooks/` keep their outputs (nbstripout does not run
there), and the MyST pages of `docs/` are not reformatted by prettier.
