# King-capture dataset

Each `moves/NNNN.moves.zst` accompanies `NNNN.parquet`. Row `i` in the move file describes row `i` in the original shard. `manifest.json` records the source shard names and hashes from the download manifest, row counts, move counts, and file sizes.

Each extra shard under `variants/` consists of a Zstandard-compressed text file with one FEN per line and a matching `.moves.zst` file in the same order. These positions come from one to three plies played from sampled source positions. The extra shards keep positions with a king capture available, positions reached after declining a king capture, and terminal boards after a king capture. The sampler declines a capture 10% of the time when another move is available. Every available capture appears in the move list.

## Move file format

Decompress the file as a Zstandard stream. Its header is the 8 bytes `KCMOV12\x01` followed by the total row count as an unsigned little-endian 64-bit integer.

Each block has two unsigned little-endian 32-bit fields for its row count and payload length in bytes. Read records in row order from the payload, taking the low-order bits first from each byte.

1. Read a 6-bit move count. If it is `63`, read 12 more bits and add `63` to that value.
2. Read that many 12-bit IDs. Each ID is `64 * from_square + to_square`, with `a1 = 0`, `b1 = 1`, and `a2 = 8`. Promotions are to queens.
3. Start the next record at the next bit. After the last record in the block, skip zero padding to the byte boundary. A zero count represents an empty move list.

`yield_move_lists` in `chess_tiny.king_capture_dataset` reads the blocks as arrays of row offsets and move IDs. Run `python3 -m chess_tiny generate-king-capture --help` for the generation options. Rerunning with the same output directory and settings resumes from completed shard pairs.

`extend-king-capture` appends a pair of variant shards sized to match the existing ones. The `--first-shard` argument takes the current number of extra shards. The extension excludes exact FENs already in the extra shards and records its sampled source shards in the manifest.
