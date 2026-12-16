export type CsvRow = Record<string, string | number>;

export function parseCsv(text: string): CsvRow[] {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(',').map((h) => h.trim());
  return lines.slice(1).map((line) => {
    const cells = line.split(',');
    const row: CsvRow = {};
    headers.forEach((h, i) => {
      const raw = (cells[i] ?? '').trim();
      const num = Number(raw);
      row[h] = raw !== '' && !Number.isNaN(num) ? num : raw;
    });
    return row;
  });
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
