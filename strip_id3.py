from pathlib import Path

count = 0
for path in Path('data/genres').rglob('*.mp3'):
    data = path.read_bytes()
    if data.startswith(b'ID3'):
        size = (data[6] << 21) | (data[7] << 14) | (data[8] << 7) | data[9]
        total_size = 10 + size
        path.write_bytes(data[total_size:])
        print(f"Stripped {path.name}", flush=True)
        count += 1
print(f"Stripped tags from {count} files")
