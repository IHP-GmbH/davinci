# Security policy

## Reporting a vulnerability

Report a security problem by opening an issue in this repository with the **Security report** form
([new issue](https://github.com/IHP-GmbH/davinci/issues/new/choose)). Include what you found, the version or commit,
and the steps or input (a layout, a rule deck, a command) that show it. The maintainers answer in the issue.

## What is in scope

| area | examples |
|---|---|
| the readers | a GDSII or OASIS file that crashes the engine, reads out of bounds or exhausts memory out of proportion to its size |
| the writers and reports | a `.lyrdb` or layout written outside the folder it was asked for |
| the installers | `install.sh` and `install_pdk.sh` changing anything beyond their plan: the environment folder, the packages and repositories the plan names, the command links, and their temporary folder |
| the build and CI | anything that lets an outside pull request run code on the project's CI machines |

A rule deck is Python code and runs with your permissions: run decks you trust, as you would any script.

## Supported versions

Security fixes go into the latest release.
