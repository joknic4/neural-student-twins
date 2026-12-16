import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

import { KnowledgeSpace, Simulation, SolvingStates } from './models';

@Injectable({ providedIn: 'root' })
export class Api {
  private readonly http = inject(HttpClient);

  knowledgeSpace(): Observable<KnowledgeSpace> {
    return this.http.get<KnowledgeSpace>('/api/knowledge-space');
  }

  simulate(stateId: string, task: string): Observable<Simulation> {
    return this.http.post<Simulation>('/api/simulations', { state_id: stateId, task });
  }

  solvingStates(task: string): Observable<SolvingStates> {
    return this.http.post<SolvingStates>('/api/solving-states', { task });
  }
}
