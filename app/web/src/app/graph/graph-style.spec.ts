import { describe, expect, it } from 'vitest';

import { Transition } from '../core/models';
import { GraphSelection, edgeLabels, edgeLook, nodeLook } from './graph-style';

const selection: GraphSelection = { stateId: 's127', skill: 'V5', solving: new Set(['s12578']) };
const edge = (source: string, target: string, skill: Transition['skill']): Transition => ({ source, target, skill });

describe('home mode', () => {
  it('draws every node and line the same', () => {
    expect(nodeLook('home', selection, 's127')).toMatchObject({ background: '#ffffff', border: '#8b949d', pressed: false });
    expect(edgeLook('home', selection, edge('s12', 's127', 'V7'))).toEqual({ color: '#d5dade', width: 1 });
  });
});

describe('states mode', () => {
  it('fills the selected state and outlines states on its learning paths', () => {
    expect(nodeLook('states', selection, 's127')).toMatchObject({ background: '#1d2733', color: '#ffffff', pressed: true });
    expect(nodeLook('states', selection, 's12')).toMatchObject({ border: '#2b5f9e' });
    expect(nodeLook('states', selection, 's1257')).toMatchObject({ border: '#2b5f9e' });
    expect(nodeLook('states', selection, 's167')).toMatchObject({ border: '#e1e4e7', color: '#6b747d' });
  });

  it('marks a line as on the path only if both ends are below or both above', () => {
    expect(edgeLook('states', selection, edge('s12', 's127', 'V7'))).toEqual({ color: '#2b5f9e', width: 1.5 });
    expect(edgeLook('states', selection, edge('s127', 's1257', 'V5'))).toEqual({ color: '#2b5f9e', width: 1.5 });
    expect(edgeLook('states', selection, edge('s12', 's1267', 'V6'))).toEqual({ color: '#e6e8ea', width: 1 });
    expect(edgeLook('states', selection, edge('s17', 's167', 'V6'))).toEqual({ color: '#e6e8ea', width: 1 });
  });

  it('labels only the lines leaving the selected state', () => {
    const edges = [edge('s127', 's1257', 'V5'), edge('s127', 's1278', 'V8'), edge('s12', 's127', 'V7')];
    expect(edgeLabels('states', selection, edges).map((label) => label.text)).toEqual(['+V5', '+V8']);
    expect(edgeLabels('skills', selection, edges)).toEqual([]);
  });
});

describe('skills mode', () => {
  it('highlights states with the skill and the lines where it is learned', () => {
    expect(nodeLook('skills', selection, 's1257')).toMatchObject({ background: '#dce8f5', border: '#2b5f9e' });
    expect(nodeLook('skills', selection, 's127')).toMatchObject({ border: '#e1e4e7' });
    expect(edgeLook('skills', selection, edge('s127', 's1257', 'V5'))).toEqual({ color: '#2b5f9e', width: 2 });
    expect(edgeLook('skills', selection, edge('s12', 's127', 'V7'))).toEqual({ color: '#d5dade', width: 1 });
  });
});

describe('simulation mode', () => {
  it('highlights solving states and rings the selected student', () => {
    expect(nodeLook('simulation', selection, 's12578')).toMatchObject({ background: '#dce8f5', ring: false });
    expect(nodeLook('simulation', selection, 's127')).toMatchObject({ background: '#ffffff', border: '#c9ced3', ring: true });
    expect(edgeLook('simulation', selection, edge('s127', 's1257', 'V5'))).toEqual({ color: '#d5dade', width: 1 });
  });
});
