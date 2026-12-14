#!/usr/bin/env python3
"""Compare zstd compressors on files: nvCOMP's GPU zstd (standard frames), libzstd
levels on the host, and clumsy-misc's compressor through its command line. Every
output is decoded by libzstd and compared with the input.

    target/nvcomp-venv/bin/python clumsy-misc/tools/zstd_bench.py --json target/bench/silesia.json target/corpus/silesia/*

The venv needs nvidia-nvcomp-cu12 and zstandard. Sizes are bytes, speeds are
MB/s of input (1e6 bytes); GPU times include the copy of the compressed bytes to
the host, not the upload of the input.
"""
import argparse, io, json, os, shlex, subprocess, sys, time
import zstandard


def decode(compressed, expected):
    reader = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(compressed), read_across_frames=True)
    return reader.read() == expected


def nvcomp_rows(data, chunk_sizes, repeats):
    from nvidia import nvcomp
    rows = []
    array = nvcomp.as_array(data).cuda()
    for chunk in chunk_sizes:
        codec = nvcomp.Codec(algorithm="Zstd", bitstream_kind=nvcomp.BitstreamKind.RAW, uncomp_chunk_size=chunk)
        compressed = bytes(codec.encode(array).cpu())
        best = float("inf")
        for _ in range(repeats):
            started = time.perf_counter()
            compressed = bytes(codec.encode(array).cpu())
            best = min(best, time.perf_counter() - started)
        decoded = codec.encode(array)
        best_decode = float("inf")
        for _ in range(repeats):
            started = time.perf_counter()
            back = codec.decode(decoded).cpu()
            best_decode = min(best_decode, time.perf_counter() - started)
        rows.append(dict(method=f"nvcomp-zstd-{chunk // 1024}k", bytes=len(compressed), seconds=best,
                         decode_seconds=best_decode, verified=decode(compressed, data) and bytes(back) == data))
    return rows


def libzstd_rows(data, levels, long_log):
    rows = []
    for level in levels:
        for long in ([None, long_log] if long_log else [None]):
            if long:
                params = zstandard.ZstdCompressionParameters.from_level(level, window_log=long, enable_ldm=True)
            else:
                params = zstandard.ZstdCompressionParameters.from_level(level)
            compressor = zstandard.ZstdCompressor(compression_params=params)
            started = time.perf_counter()
            compressed = compressor.compress(data)
            seconds = time.perf_counter() - started
            name = f"libzstd-{level}" + (f"-long{long}" if long else "")
            rows.append(dict(method=name, bytes=len(compressed), seconds=seconds, verified=decode(compressed, data)))
    return rows


def clumsy_rows(data, path, command):
    if not command:
        return []
    started = time.perf_counter()
    result = subprocess.run(command + [path], capture_output=True)
    seconds = time.perf_counter() - started
    if result.returncode != 0:
        return [dict(method="clumsy-misc", error=result.stderr.decode(errors="replace")[-400:])]
    compressed = result.stdout
    return [dict(method="clumsy-misc", bytes=len(compressed), seconds=seconds, verified=decode(compressed, data))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--json", help="write every row here")
    parser.add_argument("--levels", default="1,3,19", help="libzstd levels")
    parser.add_argument("--long", type=int, default=23, help="window log for the long-distance variants, 0 for none")
    parser.add_argument("--chunks", default="65536,131072", help="nvCOMP uncompressed chunk sizes")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--no-nvcomp", action="store_true")
    parser.add_argument("--clumsy", help="shell-quoted command that writes a zstd frame of its last argument to stdout")
    options = parser.parse_args()
    levels = [int(level) for level in options.levels.split(",") if level]
    chunks = [int(chunk) for chunk in options.chunks.split(",") if chunk]
    rows = []
    for path in options.files:
        data = open(path, "rb").read()
        file_rows = []
        if not options.no_nvcomp:
            file_rows += nvcomp_rows(data, chunks, options.repeats)
        file_rows += libzstd_rows(data, levels, options.long or None)
        file_rows += clumsy_rows(data, path, shlex.split(options.clumsy) if options.clumsy else None)
        for row in file_rows:
            row.update(file=os.path.basename(path), input=len(data))
            if "bytes" in row:
                row["ratio"] = len(data) / row["bytes"]
                row["mb_per_s"] = len(data) / row["seconds"] / 1e6
            rows.append(row)
            print(f"{row['file']:>10} {row['method']:>20} {row.get('bytes', 0):>12} {row.get('ratio', 0):>7.3f} "
                  f"{row.get('mb_per_s', 0):>10.1f} MB/s verified={row.get('verified', row.get('error'))}", flush=True)
    if options.json:
        with open(options.json, "w") as output:
            json.dump(rows, output, indent=1)
    if any(not row.get("verified", True) for row in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
