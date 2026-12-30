# Changelog

All notable changes to `langchain-cove`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor bump may break).

## [Unreleased]

## [0.1.0] - 2026-12-30

### Added

- **LangChain Deep Agents can work in a Cove VM.** This package gives a Deep Agent, and LangChain's terminal agent, a VM for its commands and files, made when it starts and deleted when it ends; every VM also expires by itself. The README has an example that runs without a server. A file over 100 MiB is refused instead of read into your program's memory; an option changes that.
