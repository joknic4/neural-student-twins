import { Component, computed, effect, input, output } from '@angular/core';

import { KnowledgeState, Transition } from '../core/models';
import { stateDigits } from '../core/states';
import { TEXT } from '../core/texts';
import { GraphMode, GraphSelection, edgeLabels, edgeLook, nodeLook } from './graph-style';
import { GRAPH_HEIGHT, POSITIONS, layoutMismatch } from './layout';

@Component({
  selector: 'app-graph',
  templateUrl: './graph.html',
  styleUrl: './graph.scss',
})
export class Graph {
  readonly states = input.required<KnowledgeState[]>();
  readonly transitions = input.required<Transition[]>();
  readonly mode = input.required<GraphMode>();
  readonly selection = input.required<GraphSelection>();
  readonly legend = input.required<string>();
  readonly nodeClick = output<string>();

  protected readonly height = GRAPH_HEIGHT;

  protected readonly nodes = computed(() =>
    this.states()
      .filter((state) => POSITIONS.has(state.id))
      .map((state) => {
        const point = POSITIONS.get(state.id)!;
        return {
          id: state.id,
          label: stateDigits(state.id) || '∅',
          aria: TEXT.nodeLabel(state.skills.map((skill) => skill.slice(1))),
          x: point.x,
          y: point.y,
          look: nodeLook(this.mode(), this.selection(), state.id),
        };
      }),
  );

  protected readonly edges = computed(() =>
    this.transitions()
      .filter((edge) => POSITIONS.has(edge.source) && POSITIONS.has(edge.target))
      .map((edge) => {
        const a = POSITIONS.get(edge.source)!;
        const b = POSITIONS.get(edge.target)!;
        return { key: edge.source + edge.target, x1: a.x, y1: a.y, x2: b.x, y2: b.y, ...edgeLook(this.mode(), this.selection(), edge) };
      }),
  );

  protected readonly labels = computed(() =>
    edgeLabels(this.mode(), this.selection(), this.transitions()).map((label) => {
      const a = POSITIONS.get(label.source)!;
      const b = POSITIONS.get(label.target)!;
      return { key: label.source + label.target, text: label.text, x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    }),
  );

  constructor() {
    effect(() => {
      const problem = layoutMismatch(this.states().map((state) => state.id));
      if (problem) console.error(problem);
    });
  }
}
