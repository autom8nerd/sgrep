# sgrep

`sgrep` is a local-first semantic search CLI for text and Markdown files.

It recursively chunks local files, embeds each chunk with a local ONNX embedding model, stores those vectors in a local `.sgrep_index` file, and lets you search by semantic similarity.

No API keys. No hosted services. No chatbot/LLM. Everything runs on your CPU.

## Status

Implemented:

- Rust CLI with `clap`
- ONNX Runtime integration via `ort`
- Recursive text/Markdown discovery via `walkdir`
- Line-based chunking with overlap
- Local binary index storage via `serde` + `bincode`
- Hugging Face `tokenizers` support for `tokenizer.json`
- Mean-pooling for transformer hidden-state outputs
- L2-normalized embeddings
- Cosine-similarity ranking
- `sgrep index <path>`
- `sgrep "query"`
- `sgrep search "query"`
- `sgrep inspect`

## Why sgrep?

Classic `grep` is exact-string search. `sgrep` is semantic search.

Examples of queries that semantic search can handle better:

- `authentication failure handling`
- `where do we parse markdown files`
- `network timeout retry logic`
- `notes about vector storage`

The query does not need to share exact words with the indexed text.

## Requirements

- Rust 1.88 or newer
- CPU-compatible ONNX embedding model
- Matching `tokenizer.json`

The recommended model is `all-MiniLM-L6-v2` exported to ONNX. It is small, fast on CPU, and produces 384-dimensional sentence embeddings.

## Build

From the repository root:

    cargo build --release

The first build may download ONNX Runtime binaries through the `ort` crate. Runtime search/indexing is local once the binary, model, and tokenizer are present.

## Model setup

By default, `sgrep` expects:

    models/all-MiniLM-L6-v2/model.onnx
    models/all-MiniLM-L6-v2/tokenizer.json

One practical source for browser/ONNX-friendly MiniLM files is the Hugging Face `Xenova/all-MiniLM-L6-v2` repository.

Create the model directory:

    mkdir -p models/all-MiniLM-L6-v2

Download model and tokenizer:

    curl -L -o models/all-MiniLM-L6-v2/model.onnx https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx
    curl -L -o models/all-MiniLM-L6-v2/tokenizer.json https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json

If you use a different ONNX export, pass paths explicitly:

    sgrep --model /path/to/model.onnx --tokenizer /path/to/tokenizer.json index ./docs

## Usage

### Index files

    sgrep index <path>

Example:

    sgrep index ./docs

This recursively discovers supported text files, chunks them, embeds each chunk, and writes `.sgrep_index`.

Supported extensions:

- `.txt`
- `.md`
- `.markdown`

Skipped directories include:

- `.git`
- `target`
- `node_modules`
- hidden directories

### Search

Default shorthand:

    sgrep "semantic query"

Explicit form:

    sgrep search "semantic query"

Example:

    sgrep "how is the index file written"

Results include:

- similarity score
- file path
- line range
- chunk preview

### Inspect the index

    sgrep inspect

This prints index metadata, including chunk count, embedding dimension, and embedded chunk count.

## Useful options

Global options:

    --model <MODEL.onnx>          Path to local ONNX model
    --tokenizer <TOKENIZER.json>  Path to local tokenizer JSON
    --index <INDEX>              Path to local index file, default .sgrep_index
    --max-seq-len <N>            Max token sequence length, default 256
    --top-k <N>                  Number of search results, default 10

Index options:

    --chunk-lines <N>            Source lines per chunk, default 20
    --overlap-lines <N>          Overlapping source lines, default 4
    --preview-limit <N>          Number of indexed chunk previews to print, default 25

Example with custom settings:

    sgrep --index ./docs.sgrep_index --top-k 5 index ./docs --chunk-lines 30 --overlap-lines 5
    sgrep --index ./docs.sgrep_index --top-k 5 "configuration loading"

## Index format

`sgrep` writes a local binary file, `.sgrep_index`, containing:

- format version
- creation timestamp
- source root
- model path
- embedding dimension
- chunk metadata
- normalized `Vec<f32>` embeddings

The format is intentionally simple for this prototype. For small to medium local repositories, linear cosine scan is fast and avoids the complexity of shipping a separate vector database.

## How embedding works

For each text chunk:

1. `tokenizer.json` converts text to token IDs.
2. The ONNX model runs locally on CPU.
3. If the model returns token-level hidden states, `sgrep` mean-pools using the attention mask.
4. The resulting vector is L2-normalized.
5. Search embeds the query the same way.
6. Cosine similarity is computed as a dot product over normalized vectors.

## Offline behavior

`sgrep` does not use API keys and does not call hosted inference APIs.

After you have:

- built the binary,
- downloaded ONNX Runtime binaries during build,
- downloaded the ONNX model,
- downloaded `tokenizer.json`,

the indexing and searching workflow runs locally.

## Limitations

- Only UTF-8 text files are indexed.
- Binary files are skipped.
- Only `.txt`, `.md`, and `.markdown` are enabled by default.
- The current search implementation uses a linear scan over vectors.
- The ONNX model must accept BERT-style inputs named:
  - `input_ids`
  - `attention_mask`
  - `token_type_ids`
- The model output must be either:
  - `[batch, embedding_dim]`, or
  - `[batch, sequence_length, hidden_dim]`

## Development

Run checks:

    cargo fmt --check
    cargo test
    cargo check

Typical development flow:

    cargo run -- index ./docs
    cargo run -- "query text"
    cargo run -- inspect

## Design goals

- Local-first
- Offline inference
- Small CPU-friendly embedding model
- Simple storage
- Clear CLI
- Useful line-numbered search results
- No LLM/chatbot behavior
