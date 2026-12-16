import { describe, expect, it } from 'vitest';

import { parseExpression } from './expression';

describe('parseExpression', () => {
  it('splits a mixed-number task into wholes, operators and fractions', () => {
    expect(parseExpression('4 1/4 - 2 3/4')).toEqual([
      { kind: 'text', text: '4' },
      { kind: 'fraction', numerator: '1', denominator: '4' },
      { kind: 'text', text: '− 2' },
      { kind: 'fraction', numerator: '3', denominator: '4' },
    ]);
  });

  it('keeps parentheses and spaces binary operators', () => {
    expect(parseExpression('(4-2)+(1/4-3/4)')).toEqual([
      { kind: 'text', text: '(4 − 2) + (' },
      { kind: 'fraction', numerator: '1', denominator: '4' },
      { kind: 'text', text: '−' },
      { kind: 'fraction', numerator: '3', denominator: '4' },
      { kind: 'text', text: ')' },
    ]);
  });

  it('writes a leading minus as a sign', () => {
    expect(parseExpression('-2/4')).toEqual([
      { kind: 'text', text: '−' },
      { kind: 'fraction', numerator: '2', denominator: '4' },
    ]);
    expect(parseExpression('-1 3/5')).toEqual([
      { kind: 'text', text: '−1' },
      { kind: 'fraction', numerator: '3', denominator: '5' },
    ]);
  });

  it('reads a negative denominator in parentheses', () => {
    expect(parseExpression('3/(-5)-4/(-5)')).toEqual([
      { kind: 'fraction', numerator: '3', denominator: '−5' },
      { kind: 'text', text: '−' },
      { kind: 'fraction', numerator: '4', denominator: '−5' },
    ]);
  });

  it('accepts the unicode minus and whole numbers', () => {
    expect(parseExpression('2 − 1/3')).toEqual([
      { kind: 'text', text: '2 −' },
      { kind: 'fraction', numerator: '1', denominator: '3' },
    ]);
    expect(parseExpression('3')).toEqual([{ kind: 'text', text: '3' }]);
  });
});
