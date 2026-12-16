import { Component, computed, input } from '@angular/core';

import { ExpressionToken, parseExpression } from './expression';

const opens = (token: ExpressionToken | undefined) => token?.kind === 'text' && token.text.endsWith('(');
const closes = (token: ExpressionToken | undefined) => token?.kind === 'text' && token.text.startsWith(')');

@Component({
  selector: 'app-expression',
  template: `
    @for (item of items(); track $index) {
      @if (item.token.kind === 'fraction') {
        <span class="fraction" [class.after-open]="item.afterOpen" [class.before-close]="item.beforeClose">
          <span class="numerator">{{ item.token.numerator }}</span>
          <span>{{ item.token.denominator }}</span>
        </span>
      } @else {
        <span>{{ item.token.text }}</span>
      }
    }
  `,
  styleUrl: './expression-view.scss',
})
export class ExpressionView {
  readonly expression = input.required<string>();

  // A fraction right after "(" or right before ")" sits tight against the parenthesis.
  protected readonly items = computed(() => {
    const tokens = parseExpression(this.expression());
    return tokens.map((token, i) => ({ token, afterOpen: opens(tokens[i - 1]), beforeClose: closes(tokens[i + 1]) }));
  });
}
