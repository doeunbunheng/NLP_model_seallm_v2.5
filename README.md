# SeaLLM-7B-v2.5 architecture and Khmer tokenization audit

This NLP course project examines the model architecture, parameter count, and how the tokenizer represents Khmer. The UDHR comparison uses six translations and takes English as the reference.

## Project setup

From this directory in PowerShell, create a Python environment for the notebooks.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Model and tokenizer configuration are in `config/`. The tokenizer vocabulary is in the original `tokenizer.json`. The six XML inputs for the notebooks are in `data/udhr/`. See [sources](references/sources.md) for the model revision and input provenance.

## Step 2 — Architecture analysis

The [architecture notebook](notebooks/01_architecture.ipynb) reads the local [model configuration](config/config.json) and derives the weight shapes used in Step 3. It uses the Python standard library and runs without downloading model weights.

- SeaLLM-7B-v2.5 uses 28 Gemma decoder blocks with a residual width of 3,072 and a configured maximum sequence length of 8,192.
- Each query, key, and value projection has an output width of 4,096 because it uses 16 heads of 256 dimensions each. RoPE provides positional information for queries and keys.
- Each block uses RMSNorm and a GeGLU feed-forward network with an intermediate width of 24,576. Gemma's default ties the vocabulary projection to the input embedding weights.

From `seallm-audit/`, launch JupyterLab with `.\.venv\Scripts\python.exe -m jupyterlab`. Open `notebooks/01_architecture.ipynb` and run all cells to regenerate [architecture.json](results/architecture.json). The checked-in JSON was generated separately and checked against the local configuration. Notebook execution remains unverified. See the [architecture notes](references/architecture.md) for implementation details and sources.

## Existing Node.js audit

The original script uses the root copies of the XML files. Its outputs provide a baseline for the notebook experiments.

Run the following commands from this directory with Node.js installed.

```sh
npm install --no-save @huggingface/tokenizers@0.2.0
node audit.cjs
```

The script regenerates `results.json` and `Khmer vocabulary.csv`. It hashes the checkpoint tokenizer and each processed UDHR input. The source XML files are included. It counts text from the preamble and all articles, excluding headings, joining body paragraphs with line feeds, and disabling special tokens. Ratios in the slides use the English count as the denominator.

The vocabulary inventory tests whether a BPE piece contains any character with the Unicode Script=Khmer property. Script counts can overlap. English, Vietnamese, Indonesian, Malay and Tagalog share the Latin script and vocabulary, so script counts cannot give exact language allocations. The CSV preserves raw token pieces and shows code points for combining marks and whitespace markers.

- [Released tokenizer](https://huggingface.co/SeaLLMs/SeaLLM-7B-v2.5/blob/main/tokenizer.json)
- [UDHR translation XML](https://github.com/eric-muller/udhr/tree/main/data/udhr)

## NLP_model_seallm_v2.5

[Open the interactive speaking guide](https://doeunbunheng.github.io/NLP_model_seallm_v2.5/). The [standalone HTML file](SeaLLM_Speaking_Guide.html) includes 61 slides, speaker scripts, demonstrations and video. The audit instructions above refer to the full local project.
