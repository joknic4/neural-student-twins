import { HttpErrorResponse } from '@angular/common/http';
import { Injectable, inject, signal } from '@angular/core';

import { Api } from './api';
import { KnowledgeSpace, Simulation, SkillId } from './models';

const START_TASK = '4 1/4 − 2 3/4';

function errorCode(error: HttpErrorResponse): string {
  const detail: unknown = error.error?.detail;
  return typeof detail === 'string' ? detail : 'server';
}

@Injectable({ providedIn: 'root' })
export class AppState {
  private readonly api = inject(Api);

  readonly space = signal<KnowledgeSpace | null>(null);
  readonly selectedState = signal('s27');
  readonly selectedSkill = signal<SkillId>('V7');
  readonly task = signal(START_TASK);
  readonly draft = signal(START_TASK);
  readonly simulation = signal<Simulation | null>(null);
  readonly student = signal(0);
  readonly pending = signal(false);
  readonly taskError = signal<string | null>(null);
  readonly solving = signal<ReadonlySet<string>>(new Set());

  // Each request gets a number; an answer that arrives after a newer request is ignored.
  private simulationRequest = 0;
  private solvingRequest = 0;
  private solvingTask: string | null = null;

  loadSpace(): void {
    this.api.knowledgeSpace().subscribe({
      next: (space) => this.space.set(space),
      error: (error: HttpErrorResponse) => console.error('Knowledge space could not be loaded', error),
    });
  }

  selectState(id: string): void {
    this.selectedState.set(id);
    this.student.set(0);
  }

  needsSimulation(): boolean {
    const result = this.simulation();
    return result === null || result.state_id !== this.selectedState();
  }

  simulate(taskText: string = this.task()): void {
    const request = ++this.simulationRequest;
    this.pending.set(true);
    this.api.simulate(this.selectedState(), taskText).subscribe({
      next: (result) => {
        if (request !== this.simulationRequest) return;
        this.simulation.set(result);
        this.task.set(taskText);
        this.draft.set(taskText);
        this.student.set(0);
        this.taskError.set(null);
        this.pending.set(false);
        this.updateSolving(result.task);
      },
      error: (error: HttpErrorResponse) => {
        if (request !== this.simulationRequest) return;
        this.taskError.set(errorCode(error));
        this.pending.set(false);
      },
    });
  }

  private updateSolving(normalizedTask: string): void {
    if (normalizedTask === this.solvingTask) return;
    this.solvingTask = normalizedTask;
    const request = ++this.solvingRequest;
    this.api.solvingStates(normalizedTask).subscribe({
      next: (result) => {
        if (request === this.solvingRequest) this.solving.set(new Set(result.state_ids));
      },
      error: (error: HttpErrorResponse) => {
        console.error('Solving states could not be loaded', error);
        if (request === this.solvingRequest) this.solvingTask = null;
      },
    });
  }
}
