export type SkillId = 'V1' | 'V2' | 'V3' | 'V4' | 'V5' | 'V6' | 'V7' | 'V8';

export interface Skill {
  id: SkillId;
  rank: number;
  prerequisites: SkillId[];
}

export interface KnowledgeState {
  id: string;
  skills: SkillId[];
}

export interface Transition {
  source: string;
  target: string;
  skill: SkillId;
}

export interface KnowledgeSpace {
  skills: Skill[];
  states: KnowledgeState[];
  transitions: Transition[];
}

export type Grade = 'correct' | 'not_reduced' | 'incorrect' | 'unreadable';

export interface SolutionStep {
  expression: string;
  skill: SkillId | null;
  bug_id: string | null;
}

export interface StudentAnswer {
  answer: string | null;
  grade: Grade;
  explained: boolean;
  steps: SolutionStep[];
}

export interface Simulation {
  task: string;
  kind: string;
  state_id: string;
  outside_training_range: boolean;
  answers: StudentAnswer[];
}

export interface SolvingStates {
  task: string;
  state_ids: string[];
}
