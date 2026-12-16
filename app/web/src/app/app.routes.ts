import { Routes } from '@angular/router';

import { Home } from './pages/home/home';
import { Simulation } from './pages/simulation/simulation';
import { Skills } from './pages/skills/skills';
import { States } from './pages/states/states';

export const routes: Routes = [
  { path: '', component: Home, title: 'Digitalni blizanci učenika' },
  { path: 'stanja', component: States, title: 'Stanja · Digitalni blizanci' },
  { path: 'vestine', component: Skills, title: 'Veštine · Digitalni blizanci' },
  { path: 'simulacija', component: Simulation, title: 'Simulacija · Digitalni blizanci' },
  { path: '**', redirectTo: '' },
];
