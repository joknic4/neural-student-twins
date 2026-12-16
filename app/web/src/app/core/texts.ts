import { SkillId } from './models';

export const SKILL_ORDER: SkillId[] = ['V7', 'V2', 'V1', 'V6', 'V5', 'V8', 'V3', 'V4'];

export interface SkillText {
  name: string;
  example: string;
  missing: string;
}

export const SKILLS: Record<SkillId, SkillText> = {
  V7: { name: 'Oduzimanje brojilaca', example: '6/7 − 4/7 = 2/7', missing: 'sabira umesto da oduzima: 10/7' },
  V2: {
    name: 'Razdvajanje celog i razlomačkog dela',
    example: '3 7/8 − 2 = 1 7/8',
    missing: 'zanemari ceo ili razlomački deo: 1',
  },
  V1: { name: 'Pretvaranje celog broja u razlomak', example: '2 = 6/3', missing: 'samo dopiše imenilac: 2/3' },
  V6: {
    name: 'Pozajmljivanje između cifara',
    example: '32/37 − 17/37 = 15/37',
    missing: 'od veće cifre oduzme manju: 25/37',
  },
  V5: { name: 'Pozajmljivanje iz celog dela', example: '3 2/5 = 2 7/5', missing: 'pozajmi, a ne umanji ceo deo: 3 7/5' },
  V8: { name: 'Skraćivanje rezultata', example: '12/18 = 2/3', missing: 'ostavi neskraćeno: 12/18' },
  V3: { name: 'Skraćivanje pre oduzimanja', example: '6/8 − 1/4 = 3/4 − 1/4', missing: 'skrati samo brojilac: 3/8' },
  V4: {
    name: 'Zajednički imenilac',
    example: '3/4 − 1/8 = 6/8 − 1/8',
    missing: 'promeni imenilac, a brojilac ne: 3/8 − 1/8',
  },
};

export const DIFFICULTY: { name: string; color: string }[] = [
  { name: 'Najlakša', color: '#cfe6d3' },
  { name: 'Laka', color: '#dbe9c9' },
  { name: 'Laka', color: '#e7ecc0' },
  { name: 'Srednja', color: '#f3ebb8' },
  { name: 'Srednje zahtevna', color: '#f8e0b3' },
  { name: 'Zahtevna', color: '#f8d2b0' },
  { name: 'Zahtevna', color: '#f5c2ae' },
  { name: 'Najteža', color: '#f0b0aa' },
];

const BUGS: Record<string, string> = {
  V1_whole_over_denominator: 'samo dopiše imenilac celom broju',
  V2_ignore_whole: 'zanemaruje cele delove',
  V2_ignore_fraction: 'zanemaruje razlomke',
  V3_skip_simplify: 'preskače pojednostavljivanje pre oduzimanja',
  V3_numerator_only: 'skraćuje samo brojilac',
  V4_subtract_denominators: 'oduzima i imenioce',
  V4_larger_denominator: 'uzima veći imenilac, a brojioce ne menja',
  V4_denominator_without_numerator: 'menja imenilac, a brojilac ne',
  V5_no_whole_decrement: 'pozajmi, a ne umanji ceo deo',
  V5_add_ten: 'dodaje 10 umesto imenioca',
  V5_smaller_from_larger: 'oduzima manji brojilac od većeg',
  V6_no_column_borrow: 'od veće cifre oduzima manju',
  V7_add_instead: 'sabira umesto da oduzima',
  V8_leave_unreduced: 'ostavlja rezultat neskraćen',
  V8_reduce_numerator_only: 'deli samo brojilac',
};

export function bugText(bugId: string): string {
  return BUGS[bugId] ?? (bugId.endsWith('_fallback_skip') ? 'preskače korak' : 'greška iz kataloga');
}

export const TEXT = {
  brand: 'Digitalni blizanci',
  nav: { states: 'Stanja', skills: 'Veštine', simulation: 'Simulacija' },
  home: {
    title: 'Digitalni blizanci učenika',
    intro:
      'Neuronska mreža koja rešava zadatke kao učenik sa izabranim znanjem, zajedno sa njegovim greškama. ' +
      'Svaki čvor na grafu je jedno takvo stanje znanja, na primeru oduzimanja razlomaka.',
    choices: [
      { route: '/stanja', title: 'Istraži stanja znanja', text: 'Šta učenik zna i šta može sledeće da nauči' },
      { route: '/vestine', title: 'Upoznaj veštine', text: 'Primer, preduslovi i tipična greška za svaku' },
      { route: '/simulacija', title: 'Simuliraj učenika', text: 'Izaberi stanje, zadaj zadatak i prati postupak' },
    ],
  },
  legend: {
    home: 'Broj u čvoru = savladane veštine. Dole nijedna, gore svih osam.',
    states: 'Plavo: putevi učenja kroz izabrano stanje.',
    skills: (skill: string) => `Plavo: stanja koja imaju ${skill}. Plave linije: gde se ona uči.`,
    simulation: 'Plavo: stanja čiji je najverovatniji odgovor tačan. Okvir: izabrani učenik.',
  },
  states: {
    mastered: (count: number) => `Savladano ${count} od 8 veština`,
    knows: 'zna',
    doesNotKnow: 'ne zna',
    next: 'Sledeće može da nauči',
    simulate: 'Simuliraj ovog učenika',
  },
  skills: {
    title: 'Osam veština',
    intro: 'Poređane po težini, od najlakše ka najtežoj. Klik na veštinu boji stanja koja je imaju.',
    example: 'Primer',
    prerequisites: 'Preduslovi',
    none: 'nema',
    missing: 'Ko je nema',
  },
  simulation: {
    student: (state: string) => `Učenik ${state}`,
    hint: 'Drugo stanje biraš klikom na graf.',
    taskLabel: 'Zadatak',
    solve: 'Reši',
    students: 'Pet učenika iz istog stanja',
    taskStep: 'zadatak',
    finalStep: 'zapisuje odgovor',
    missingSkill: (skill: string, bug: string) => `Nema ${skill}: ${bug}`,
    notExplained: 'Ovaj postupak ne odgovara nijednoj grešci iz kataloga.',
    outsideRange: 'Mreža nije učila na ovakvim brojevima, pa odgovor može biti nepouzdan.',
    studentLabel: (index: number, correct: boolean) => `Učenik ${index}, ${correct ? 'tačno' : 'netačno'}`,
    verdict: {
      correct: 'Tačno',
      not_reduced: 'Netačno: vrednost je dobra, ali nije skraćeno',
      incorrect: 'Netačno',
      unreadable: 'Nečitljiv odgovor',
    },
    presets: [
      '6/7 − 4/7',
      '3 7/8 − 2',
      '2 − 1/3',
      '5/8 − 1/8',
      '32/37 − 17/37',
      '3 2/5 − 4/5',
      '4 1/4 − 2 3/4',
      '3/4 − 1/8',
    ],
  },
  errors: {
    empty_task: 'Upiši zadatak, na primer 4 1/4 - 2 3/4',
    unreadable_task: 'Ne mogu da pročitam zadatak. Napiši ga ovako: 4 1/4 - 2 3/4',
    zero_denominator: 'Imenilac ne sme biti 0.',
    negative_result: 'Prvi broj mora da bude veći od drugog.',
    unsupported_task: 'Mreža ne rešava ovakav zadatak.',
    task_too_long: 'Zadatak je predugačak za mrežu.',
    unknown_state: 'Nepoznato stanje znanja.',
    server: 'Server ne odgovara. Pokušaj ponovo.',
  } as Record<string, string>,
  nodeLabel: (skills: string[]) =>
    skills.length ? `Stanje sa veštinama ${skills.join(', ')}` : 'Stanje bez veština',
};
