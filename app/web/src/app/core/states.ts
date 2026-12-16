// State ids from the API look like "s127"; the empty state is "s0".
export function stateDigits(stateId: string): string {
  const digits = stateId.slice(1);
  return digits === '0' ? '' : digits;
}

export function stateId(digits: string): string {
  return 's' + (digits || '0');
}

export function stateTitle(stateId: string): string {
  const digits = stateDigits(stateId);
  return digits ? '{' + digits.split('').join(', ') + '}' : '∅';
}
