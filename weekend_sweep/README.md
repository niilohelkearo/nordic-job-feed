# Weekend Firecrawl Sweep

Optional manual/weekend search-index sweep for sources that lack direct public JSON/RSS feeds:
- Boutique consulting firms (`Reddal`, `August Associates`, `Valor Partners`, `Korkia`, `NHG`, `MBB`, `Big 4`)
- Public `site:linkedin.com/jobs/view` index hits
- `duunitori.fi` search-index recovery (never `--scrape`s `duunitori.fi`, respecting its `robots.txt` `Disallow: /`)

## Usage

```bash
# Preview exact firecrawl search commands without spending credits
uv run python weekend_sweep/weekend_firecrawl_sweep.py --dry-run

# Run Duunitori index recovery only
uv run python weekend_sweep/weekend_firecrawl_sweep.py --only duunitori

# Run niche consulting + LinkedIn index sweep only
uv run python weekend_sweep/weekend_firecrawl_sweep.py --only weekend
```

Customize queries by editing `weekend_sweep/queries.json` or passing `--queries-file <path>`.
