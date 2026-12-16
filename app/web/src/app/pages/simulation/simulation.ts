import { Component, OnInit, computed, inject } from '@angular/core';

import { AppState } from '../../core/app-state';
import { SolutionStep, StudentAnswer } from '../../core/models';
import { stateTitle } from '../../core/states';
import { SKILLS, TEXT, bugText } from '../../core/texts';
import { ExpressionView } from '../../shared/expression-view';

interface StepRow {
  expression: string;
  note: string;
  wrong: boolean;
}

function stepNote(step: SolutionStep): Omit<StepRow, 'expression'> {
  const text = TEXT.simulation;
  if (step.bug_id && step.skill) return { note: text.missingSkill(step.skill, bugText(step.bug_id)), wrong: true };
  if (step.skill) return { note: `${step.skill} ${SKILLS[step.skill].name.toLowerCase()}`, wrong: false };
  return { note: text.finalStep, wrong: false };
}

@Component({
  selector: 'app-simulation',
  imports: [ExpressionView],
  templateUrl: './simulation.html',
  styleUrl: './simulation.scss',
})
export class Simulation implements OnInit {
  protected readonly state = inject(AppState);
  protected readonly text = TEXT.simulation;

  protected readonly title = computed(() => this.text.student(stateTitle(this.state.selectedState())));
  protected readonly error = computed(() => {
    const code = this.state.taskError();
    return code ? (TEXT.errors[code] ?? TEXT.errors['unreadable_task']) : null;
  });
  protected readonly answers = computed(() => this.state.simulation()?.answers ?? []);
  protected readonly current = computed<StudentAnswer | null>(() => this.answers()[this.state.student()] ?? null);

  protected readonly steps = computed<StepRow[]>(() => {
    const simulation = this.state.simulation();
    const answer = this.current();
    if (!simulation || !answer) return [];
    const taskRow = { expression: simulation.task, note: this.text.taskStep, wrong: false };
    const rows = answer.steps.map((step) =>
      answer.explained ? { expression: step.expression, ...stepNote(step) } : { expression: step.expression, note: '', wrong: false },
    );
    return [taskRow, ...rows];
  });

  ngOnInit(): void {
    if (this.state.needsSimulation()) this.state.simulate();
  }

  protected typed(event: Event): void {
    this.state.draft.set((event.target as HTMLInputElement).value);
  }

  protected submit(event: Event): void {
    event.preventDefault();
    if (!this.state.pending()) this.state.simulate(this.state.draft());
  }

  protected usePreset(task: string): void {
    this.state.draft.set(task);
    this.state.simulate(task);
  }

  protected isCorrect(answer: StudentAnswer): boolean {
    return answer.grade === 'correct';
  }
}
