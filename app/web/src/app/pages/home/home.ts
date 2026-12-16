import { Component } from '@angular/core';
import { RouterLink } from '@angular/router';

import { TEXT } from '../../core/texts';

@Component({
  selector: 'app-home',
  imports: [RouterLink],
  templateUrl: './home.html',
  styleUrl: './home.scss',
})
export class Home {
  protected readonly text = TEXT.home;
}
