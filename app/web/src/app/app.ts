import { Component, computed, inject } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { NavigationEnd, Router, RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { filter, map } from 'rxjs';

import { AppState } from './core/app-state';
import { TEXT } from './core/texts';
import { Graph } from './graph/graph';
import { GraphMode, GraphSelection } from './graph/graph-style';

const MODES: Record<string, GraphMode> = { '/stanja': 'states', '/vestine': 'skills', '/simulacija': 'simulation' };

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, RouterLink, RouterLinkActive, Graph],
  templateUrl: './app.html',
  styleUrl: './app.scss',
})
export class App {
  protected readonly state = inject(AppState);
  private readonly router = inject(Router);
  protected readonly text = TEXT;

  private readonly url = toSignal(
    this.router.events.pipe(
      filter((event): event is NavigationEnd => event instanceof NavigationEnd),
      map((event) => event.urlAfterRedirects.split('?')[0]),
    ),
    { initialValue: '/' },
  );

  protected readonly mode = computed<GraphMode>(() => MODES[this.url()] ?? 'home');

  protected readonly selection = computed<GraphSelection>(() => ({
    stateId: this.state.selectedState(),
    skill: this.state.selectedSkill(),
    solving: this.state.solving(),
  }));

  protected readonly legend = computed(() => {
    const legend = TEXT.legend;
    switch (this.mode()) {
      case 'states':
        return legend.states;
      case 'skills':
        return legend.skills(this.state.selectedSkill());
      case 'simulation':
        return legend.simulation;
      default:
        return legend.home;
    }
  });

  constructor() {
    this.state.loadSpace();
  }

  protected onNodeClick(stateId: string): void {
    this.state.selectState(stateId);
    if (this.mode() === 'simulation') this.state.simulate();
    else if (this.mode() !== 'states') this.router.navigateByUrl('/stanja');
  }
}
