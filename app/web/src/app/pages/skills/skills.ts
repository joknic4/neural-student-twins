import { Component, computed, inject } from '@angular/core';

import { AppState } from '../../core/app-state';
import { SkillId } from '../../core/models';
import { DIFFICULTY, SKILLS, SKILL_ORDER, TEXT } from '../../core/texts';

@Component({
  selector: 'app-skills',
  templateUrl: './skills.html',
  styleUrl: './skills.scss',
})
export class Skills {
  private readonly state = inject(AppState);
  protected readonly text = TEXT.skills;

  protected readonly rows = computed(() => {
    const prerequisites = new Map(this.state.space()?.skills.map((skill) => [skill.id, skill.prerequisites]) ?? []);
    return SKILL_ORDER.map((skill, rank) => ({
      id: skill,
      ...SKILLS[skill],
      difficulty: DIFFICULTY[rank],
      prerequisites: (prerequisites.get(skill) ?? []).join(', ') || this.text.none,
      open: skill === this.state.selectedSkill(),
    }));
  });

  protected pick(skill: SkillId): void {
    this.state.selectedSkill.set(skill);
  }
}
