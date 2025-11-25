# Dewey Classifier

`dewey_classifier.py` is an AI-inspired utility that walks any directory tree, inspects every readable file, and sorts it into the best-fitting top-level Dewey Decimal category. It can optionally offload classification to ChatGPT, move files into Dewey folders, or simply produce CSV-based catalogs for auditing.

## Features

- **Heuristic classification**: Token scoring, keyword weights, and file-type hints combine to estimate Dewey classes locally.
- **ChatGPT assist (optional)**: Supply an `OPENAI_API_KEY` and pass `--use-chatgpt` to delegate classification to a large language model (with local fallback if unavailable).
- **Structured cataloging**: Non-move mode writes `catalog.csv` inside each Dewey folder with file metadata (relative path, size, category, suffix).
- **Safe move mode**: Add `--move` to physically relocate files into Dewey-specific folders like `000_Computer_science,_information,_general_works`.
- **Robust text ingestion**: Attempts UTF‑8 then Latin‑1 decoding, skipping binary-like data while handling most source/document formats.

## Requirements

- Python 3.9+
- Standard library only (local mode)
- `requests` package **only** if `--use-chatgpt` is combined with `OPENAI_API_KEY`

Install `requests` if needed:

```bash
pip install requests
```

## Usage

### Basic catalog (local heuristics)

```bash
python3 dewey_classifier.py /path/to/root
```

Creates `dewey_catalog/XXX_Label/catalog.csv` entries for each file without moving anything.

### Move files into Dewey folders

```bash
python3 dewey_classifier.py /path/to/root --move
```

Each file is relocated into the corresponding Dewey directory under `dewey_catalog/`.

### ChatGPT-powered classification

```bash
export OPENAI_API_KEY=sk-...
python3 dewey_classifier.py /path/to/root --use-chatgpt
```

You can override the default model:

```bash
python3 dewey_classifier.py /path/to/root --use-chatgpt --openai-model gpt-4o-mini
```

The script automatically falls back to local heuristics if the key or `requests` module is missing, or if the API encounters an error.

### Custom output folder

```bash
python3 dewey_classifier.py /path/to/root --out my_catalog
```

## Output Structure

```
dewey_catalog/
├── 000_Computer_science,_information,_general_works/
│   ├── catalog.csv
│   └── ...
├── 100_Philosophy_&_psychology/
│   ├── catalog.csv
│   └── ...
└── ...
```

Each `catalog.csv` contains:

| relative_path | size_bytes | category                            | suffix |
|---------------|------------|-------------------------------------|--------|
| docs/report.md| 20480      | 300 Social sciences                 | .md    |

## Tips

- Keep `OPENAI_API_KEY` secret and avoid committing it to version control.
- For very large trees, consider running on a copy or in `--move` mode to avoid rescanning already classified files.
- Extend `DEWEY_CATEGORIES` or keyword lists inside the script if you need finer control.

## License

MIT (or adapt as needed for your project). Have fun reorganizing those files!

