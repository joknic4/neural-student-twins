import { SkillId, Transition } from '../core/models';
import { stateDigits } from '../core/states';

export type GraphMode = 'home' | 'states' | 'skills' | 'simulation';

export interface GraphSelection {
  stateId: string;
  skill: SkillId;
  solving: ReadonlySet<string>;
}

export interface NodeLook {
  background: string;
  border: string;
  color: string;
  ring: boolean;
  pressed: boolean;
}

export interface EdgeLook {
  color: string;
  width: number;
}

export interface EdgeLabel {
  source: string;
  target: string;
  text: string;
}

const INK = '#1d2733';
const BLUE = '#2b5f9e';
const BLUE_LIGHT = '#dce8f5';
const WHITE = '#ffffff';
const FADED_TEXT = '#6b747d';
const FADED_BORDER = '#e1e4e7';

function isSubset(a: string, b: string): boolean {
  const skills = stateDigits(b);
  return stateDigits(a)
    .split('')
    .every((skill) => skills.includes(skill));
}

function onPathThrough(stateId: string, selected: string): boolean {
  return isSubset(stateId, selected) || isSubset(selected, stateId);
}

function hasSkill(stateId: string, skill: SkillId): boolean {
  return stateDigits(stateId).includes(skill.slice(1));
}

const plain = (border: string): NodeLook => ({ background: WHITE, border, color: INK, ring: false, pressed: false });
const faded = (): NodeLook => ({ background: WHITE, border: FADED_BORDER, color: FADED_TEXT, ring: false, pressed: false });
const highlighted = (): NodeLook => ({ background: BLUE_LIGHT, border: BLUE, color: INK, ring: false, pressed: false });

export function nodeLook(mode: GraphMode, selection: GraphSelection, stateId: string): NodeLook {
  const selected = stateId === selection.stateId;
  switch (mode) {
    case 'home':
      return plain('#8b949d');
    case 'states':
      if (selected) return { background: INK, border: INK, color: WHITE, ring: false, pressed: true };
      return onPathThrough(stateId, selection.stateId) ? plain(BLUE) : faded();
    case 'skills':
      return hasSkill(stateId, selection.skill) ? highlighted() : faded();
    case 'simulation': {
      const look = selection.solving.has(stateId) ? highlighted() : plain('#c9ced3');
      return { ...look, ring: selected, pressed: selected };
    }
  }
}

export function edgeLook(mode: GraphMode, selection: GraphSelection, edge: Transition): EdgeLook {
  if (mode === 'states') {
    const selected = selection.stateId;
    const below = isSubset(edge.source, selected) && isSubset(edge.target, selected);
    const above = isSubset(selected, edge.source) && isSubset(selected, edge.target);
    return below || above ? { color: BLUE, width: 1.5 } : { color: '#e6e8ea', width: 1 };
  }
  if (mode === 'skills' && edge.skill === selection.skill) return { color: BLUE, width: 2 };
  return { color: '#d5dade', width: 1 };
}

export function edgeLabels(mode: GraphMode, selection: GraphSelection, edges: Transition[]): EdgeLabel[] {
  if (mode !== 'states') return [];
  return edges
    .filter((edge) => edge.source === selection.stateId)
    .map((edge) => ({ source: edge.source, target: edge.target, text: '+' + edge.skill }));
}
