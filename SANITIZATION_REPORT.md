# Sanitization Report

This directory is a publishable copy of `mygov6` with sensitive runtime artifacts and local secrets removed.

## Removed

- `.env` (contained local API keys and remote credentials)
- `runs/` historical run artifacts
- `lab/` experiment worktrees and reports
- `uploads/` local uploaded content
- `memory/store.json` and `memory/store.pre_taylorseer_cleanup_20260322.json`

## Added

- `.env.example` with placeholder values
- `.gitkeep` files for empty runtime directories (`runs/`, `lab/`, `uploads/`, `memory/`)

## Note

Before pushing, configure your own local `.env` from `.env.example` and keep `.env` out of version control.

