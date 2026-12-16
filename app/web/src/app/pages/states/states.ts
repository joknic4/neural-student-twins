import { Component, computed, inject } from '@angular/core';
import { Router } from '@angular/router';

import { AppState } from '../../core/app-state';
import { stateDigits, stateTitle } from '../../core/states';
import { SKILLS, SKILL_ORDER, TEXT } from '../../core/texts';

@Component({
  selector: 'app-states',
  templateUrl: './states.html',
  styleUrl: './states.scss',
})
export class States {
  private readonly state = inject(AppState);
  private readonly router = inject(Router);
  protected readonly text = TEXT.states;

  protected readonly title = computed(() => stateTitle(this.state.selectedState()));
  protected readonly owned = computed(() => stateDigits(this.state.selectedState()));

  protected readonly rows = computed(() =>
    SKILL_ORDER.map((skill) => ({ id: skill, name: SKILLS[skill].name, known: this.owned().includes(skill.slice(1)) })),
  );

  protected readonly next = computed(() =>
    (this.state.space()?.transitions ?? [])
      .filter((edge) => edge.source === this.state.selectedState())
      .sort((a, b) => SKILL_ORDER.indexOf(a.skill) - SKILL_ORDER.indexOf(b.skill))
      .map((edge) => ({ target: edge.target, label: `${edge.skill} ${SKILLS[edge.skill].name}` })),
  );

  protected learn(target: string): void {
    this.state.selectState(target);
  }

  protected simulate(): void {
    this.router.navigateByUrl('/simulacija');
  }
}
