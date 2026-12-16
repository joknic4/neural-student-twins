import { stateId } from '../core/states';

// Left-to-right order inside each level, bottom (no skills) to top (all eight).
// This order keeps the lines readable; positions follow from it.
export const LEVELS: string[][] = [
  [''],
  ['1', '2', '7'],
  ['12', '17', '27', '67'],
  ['127', '167', '267'],
  ['1278', '1267', '1257'],
  ['12378', '12678', '12578', '12567'],
  ['123678', '123578', '124678', '125678'],
  ['1234678', '1235678', '1245678'],
  ['12345678'],
];

export interface Point {
  x: number;
  y: number;
}

export const GRAPH_HEIGHT = 690;

export const POSITIONS: ReadonlyMap<string, Point> = new Map(
  LEVELS.flatMap((level, depth) =>
    level.map((digits, j): [string, Point] => [
      stateId(digits),
      { x: 50 + (j - (level.length - 1) / 2) * 24, y: 4 + (8 - depth) * 11.5 },
    ]),
  ),
);

export function layoutMismatch(stateIds: string[]): string | null {
  const expected = [...POSITIONS.keys()].sort();
  const actual = [...stateIds].sort();
  if (expected.length === actual.length && expected.every((id, i) => id === actual[i])) return null;
  const missing = actual.filter((id) => !POSITIONS.has(id));
  const extra = expected.filter((id) => !actual.includes(id));
  return `Graph layout does not match the states from the API. Not in layout: [${missing}]; not in API: [${extra}]`;
}
