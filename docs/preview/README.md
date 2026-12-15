# ATLAS field explorer

The initial static preview displays a genuine recorded March 17 reconstruction and benchmark charts transcribed from the experiment logs. The interactive explorer is generated from your local `global_field.csv`, `observations.csv`, and `metadata.json` files. Run from the repository root:

```bash
python -m pip install plotly
python scripts/build_research_preview.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000/preview/ . The explorer offers timestamp playback within one date/context/seed/interval configuration, six scientific layers, actual selected observations, an inspector, and a distance-support mask. The snapshot payload is rounded to four decimal places for display; exact numerical benchmark tables are retained separately. All timestamps are archived, not current-time streaming measurements. The browser uses a local Plotly bundle; no API credentials are needed. The exported constellation maps visualize source-snapshot pierce points and receiver positions, not satellite orbits. Raw data and checkpoints are not copied.

For GitHub Pages, choose Settings → Pages → Deploy from a branch → main → /docs, then visit the Pages URL plus `/preview/`. GitHub's README renders static images, not executable JavaScript. Publish only data derivatives that you have the right to redistribute; consult original Madrigal data-use and attribution requirements. 
