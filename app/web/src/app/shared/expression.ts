export type ExpressionToken =
  | { kind: 'text'; text: string }
  | { kind: 'fraction'; numerator: string; denominator: string };

const FRACTION = /^(\d+|\?)\/(\(-?\d+\)|\d+)/;
const NUMBER = /^\d+/;

function denominatorText(raw: string): string {
  return raw.replace(/[()]/g, '').replace('-', '−');
}

// A minus is unary at the start, after "(" or after another operator.
function isUnaryMinus(previous: string): boolean {
  return previous === '' || previous === '(' || previous === '+' || previous === '-' || previous === '=';
}

export function parseExpression(source: string): ExpressionToken[] {
  const tokens: ExpressionToken[] = [];
  let text = '';
  let previous = '';
  const flush = () => {
    const clean = text.replace(/\s+/g, ' ').trim();
    if (clean) tokens.push({ kind: 'text', text: clean });
    text = '';
  };

  let rest = source.replace(/[−–]/g, '-');
  while (rest.length) {
    const fraction = FRACTION.exec(rest);
    if (fraction) {
      flush();
      tokens.push({ kind: 'fraction', numerator: fraction[1], denominator: denominatorText(fraction[2]) });
      previous = '0';
      rest = rest.slice(fraction[0].length);
      continue;
    }
    const number = NUMBER.exec(rest);
    if (number) {
      text += number[0];
      previous = '0';
      rest = rest.slice(number[0].length);
      continue;
    }
    const char = rest[0];
    rest = rest.slice(1);
    if (char === ' ') {
      text += ' ';
      continue;
    }
    if (char === '-') text += isUnaryMinus(previous) ? ' −' : ' − ';
    else if (char === '+' || char === '=') text += ` ${char} `;
    else text += char;
    previous = char;
  }
  flush();
  return tokens;
}
