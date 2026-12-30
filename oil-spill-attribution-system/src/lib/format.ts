/** "2019-01-01T03:42:35+00:00" -> "1 Jan 2019, 03:42 UTC" */
export function fmtTime(iso?: string | null): string {
  if (!iso) return 'Time not recorded';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${d.toLocaleString('en-GB', {
    day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', timeZone: 'UTC',
  })} UTC`;
}

export function fmtPos(lat: number, lng: number, digits = 2): string {
  return `${Math.abs(lat).toFixed(digits)}°${lat < 0 ? 'S' : 'N'}, ${Math.abs(lng).toFixed(digits)}°${lng < 0 ? 'W' : 'E'}`;
}

export const vesselType = (t: string) => t.replace(/_/g, ' ').toLowerCase();

export function timeGap(hours: number): string {
  return hours === 0 ? 'covers release time' : `${hours.toFixed(1)} h from release`;
}
