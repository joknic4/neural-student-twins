# FrcSub: the 20 problems and the 8 skills

Companion to `frcsub_responses.csv` and `frcsub_qmatrix.csv`. Column `ItemN` in the responses file is problem N below, and row N of the Q-matrix lists the skills that problem requires.

## The 20 problems

All problems are fraction subtraction: `minuend − subtrahend`. A mixed number is written with a space (`3 1/2` means three and a half).

| # | Problem | Correct answer | Skills required (Q-matrix) | Answered correctly |
| --- | --- | --- | --- | --- |
| 1 | 5/3 − 3/4 | 11/12 | S4, S6, S7 | 53% |
| 2 | 3/4 − 3/8 | 3/8 | S4, S7 | 58% |
| 3 | 5/6 − 1/9 | 13/18 | S4, S7 | 51% |
| 4 | 3 1/2 − 2 3/2 | 0 | S2, S3, S5, S7 | 53% |
| 5 | 4 3/5 − 3 4/10 | 1 1/5 | S2, S4, S7, S8 | 58% |
| 6 | 6/7 − 4/7 | 2/7 | S7 | 79% |
| 7 | 3 − 2 1/5 | 4/5 | S1, S2, S7 | 40% |
| 8 | 2/3 − 2/3 | 0 | S7 | 75% |
| 9 | 3 7/8 − 2 | 1 7/8 | S2 | 65% |
| 10 | 4 4/12 − 2 7/12 | 1 3/4 | S2, S5, S7, S8 | 38% |
| 11 | 4 1/3 − 2 4/3 | 1 | S2, S5, S7 | 47% |
| 12 | 11/8 − 1/8 | 1 1/4 | S7, S8 | 73% |
| 13 | 3 3/8 − 2 5/6 | 13/24 | S2, S4, S5, S7 | 29% |
| 14 | 3 4/5 − 3 2/5 | 2/5 | S2, S7 | 72% |
| 15 | 2 − 1/3 | 1 2/3 | S1, S7 | 45% |
| 16 | 4 5/7 − 1 4/7 | 3 1/7 | S2, S7 | 70% |
| 17 | 7 3/5 − 4/5 | 6 4/5 | S2, S5, S7 | 43% |
| 18 | 4 1/10 − 2 8/10 | 1 3/10 | S2, S5, S6, S7 | 47% |
| 19 | 4 − 1 4/3 | 1 2/3 | S1, S2, S3, S5, S7 | 31% |
| 20 | 4 1/3 − 1 5/3 | 1 2/3 | S2, S3, S5, S7 | 39% |

- "Correct answer" is computed from the problem (exact arithmetic), written as a mixed number in simplest form. It is not in the original data.
- "Answered correctly" is the share of the 536 students with a 1 in that column.

Source of the problem texts: Table 12 in Zhang, DeCarlo & Ying (2013), https://arxiv.org/pdf/1303.0426, who take them from Tatsuoka (1990). The PDF text of that table was garbled for mixed numbers, so I rebuilt the notation myself. Please compare the table above with the original table once before relying on it.

### Check against the Q-matrix

I checked the problem texts with simple rules (different denominators, a smaller fraction part in the minuend, a result that can be reduced, and so on) and compared the skills they imply with the Q-matrix. Skills S1, S2, S4, S7 and S8 agree on all 20 problems, S5 on 19 of 20 (exception: problem 19), and S3 on 19 of 20 (exception: problem 11). Skill S6 cannot be checked this way. The three places where the Q-matrix and the problem text do not agree are listed here, so nothing surprises you later:

- **Problem 1 (5/3 − 3/4)** has S6 (column borrow) in the Q-matrix, but the calculation (20/12 − 9/12) does not obviously need a borrow.
- **Problem 11 (4 1/3 − 2 4/3)** has an improper fraction in the subtrahend like problems 4, 19 and 20, but the Q-matrix does not mark S3 for it.
- **Problem 19 (4 − 1 4/3)** has S5 (borrow from the whole number) in the Q-matrix although the minuend is a whole number. Problem 7 (3 − 2 1/5) has the same shape but no S5, because there the whole number is converted to a fraction (S1) and nothing is borrowed.

These are properties of the expert-defined Q-matrix (de la Torre & Douglas, 2004) and are not errors in the CSV files.

## The 8 skills

The Q-matrix labels from the literature are short ("borrow from whole number part"). The column "What the student can do" is my explanation of them, with an example taken from the test itself. Treat it as an interpretation, not a quote.

| Skill | Label in the literature | What the student can do | Example from the test | Problems |
| --- | --- | --- | --- | --- |
| S1 | Convert a whole number to a fraction | Writes a whole number as a fraction with the denominator needed (3 = 15/5) so it can be subtracted from a fraction. | 3 − 2 1/5: write 3 as 15/5 | 3 |
| S2 | Separate a whole number from a fraction | Treats a mixed number as a whole part plus a fraction part and handles them separately. | 3 7/8 − 2: 3 − 2 = 1, the fraction 7/8 stays, so 1 7/8 | 13 |
| S3 | Simplify before subtracting | Rewrites an improper fraction part inside a mixed number before the subtraction starts. | 3 1/2 − 2 3/2: write 2 3/2 as 3 1/2, so the difference is 0 | 3 |
| S4 | Find a common denominator | Changes fractions with different denominators to the same denominator. | 3/4 − 3/8: write 3/4 as 6/8, then 6/8 − 3/8 | 5 |
| S5 | Borrow from the whole number part | When the fraction part of the minuend is smaller, takes 1 from the whole part and adds it to the fraction. | 4 4/12 − 2 7/12: write 4 4/12 as 3 16/12 | 8 |
| S6 | Column borrow to subtract the second numerator from the first | When the top numerator is too small for the bottom one, adds the denominator to the top numerator (borrow in the column) and subtracts. | 4 1/10 − 2 8/10: 1/10 becomes 11/10, then 11/10 − 8/10 = 3/10 | 2 |
| S7 | Subtract numerators | Subtracts the numerators and keeps the common denominator. | 6/7 − 4/7 = 2/7 | 19 |
| S8 | Reduce answers to simplest form | Divides numerator and denominator by their common factor, and writes an improper result as a mixed number. | 11/8 − 1/8 = 10/8 = 5/4 = 1 1/4 | 3 |

Notes:

- S5 and S6 are close in meaning and together appear only in problem 18. In this test S5 is mainly "take one from the whole part" and S6 is "fix the numerators in the column".
- S7 is needed in 19 of 20 problems (all except problem 9). Only S2 (problem 9) and S7 (problems 6 and 8) have problems that need just that one skill. The other skills always appear together with others, and the weakly covered S3 and S6 are hard to tell apart from them in the data (Zhang et al., 2013).
- How the skills map to wrong answers is not in the data (it has only correct/incorrect). The classic reference for typical errors on this test is Tatsuoka (1984).
