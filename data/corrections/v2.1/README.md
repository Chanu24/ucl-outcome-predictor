# v2.1 | Serie A correction only

**Separate data patch, 29 December 2026. No experiment uses this patch.** The v2 pipeline reads only the original raw inputs. Its 30,658 league results and all model outputs remain unchanged.

[Ten corrections](serie-a.csv) come from [openfootball Italy, matchday 38](https://openfootball.github.io/italy/2024-25_1-seriea.html), distributed under [CC0 1.0](https://github.com/openfootball/italy). The original identifiers come from [football.json](https://github.com/openfootball/football.json/tree/d2e7f3a19cc33c927bc094a6206e6251475cfa20). The club reports below independently confirm the scores. No club report text, branding or imagery is redistributed.

| Local date | Match | Score | Official check |
|---|---|---|---|
| 23 May 2025 | Como v Inter | 0–2 | [Club record](https://www.inter.it/en/match_center/5285) |
| 23 May 2025 | Napoli v Cagliari | 2–0 | [Club record](https://sscnapoli.it/en/news/siamo-c4mpioni-ditalia) |
| 24 May 2025 | Bologna v Genoa | 1–3 | [Club record](https://www.bolognafc.it/storico-stagione/2024-25/) |
| 24 May 2025 | Milan v Monza | 2–0 | [Club record](https://www.acmilan.com/en/match-center/2024-25-serie-a-ac-milan-monza-g2456479) |
| 25 May 2025 | Atalanta v Parma | 2–3 | [Club record](https://en.atalanta.it/videos/atalanta-2-3-parma-luca-percassi-a-great-season) |
| 25 May 2025 | Empoli v Verona | 1–2 | [Club record](https://www.hellasverona.it/en/news/2024-25-serie-a-enilive-verona-wins-in-empoli-and-will-play-in-serie-a-for-the-seventh-consecutive-season) |
| 25 May 2025 | Lazio v Lecce | 0–1 | [Club record](https://www.sslazio.it/it/news/match-report/serie-a-enilive-or-lazio-lecce-le-formazioni-ufficiali) |
| 25 May 2025 | Torino v Roma | 0–2 | [Club record](https://www.asroma.com/en/news/73295/gallery-torino-0-2-roma) |
| 25 May 2025 | Udinese v Fiorentina | 2–3 | [Club record](https://www.udinese.it/news/squadra/udinese-fiorentina-2-3) |
| 25 May 2025 | Venezia v Juventus | 2–3 | [Club record](https://www.juventus.com/en/news/articles/juve-qualify-for-ucl-with-victory-over-venezia?appview=true) |

## Reconstructing the variant

Use a disposable copy of the pinned snapshot. Verify the base SHA-256 for `2024-25/it.1.json` is `7d9bb936de3ccaeec54d57371512a58a5eeb21277e7d5f0882911a834d22b659`. The UTF-8 CSV with LF endings hashes to `bca54372fa822c145be870028dadce1ddb1ea823169d5cf2e8fb33dd056824f5`. Match each row by source file, date and both exact source names. Require one match with an empty score, then set its score.ft to the two integers in home–away order. Reject duplicates and overwrites. This gives 380 scored Italian fixtures and 30,668 domestic results in total. Run parsing onward in isolation if later approved for analysis. A new fetch would restore v2. Label any future results **post hoc v2.1 sensitivity analysis** and keep them outside v2 metrics. No model reselection.

## Two exceptional fixtures outside the patch

- **Nantes v Toulouse, 17 May 2026.** [Ligue 1](https://ligue1.com/fr/articles/l1_article_5119-j34-nantes-toulouse-definitivement-arrete) confirmed abandonment. The [LFP decision of 27 May](https://www.lfp.fr/article/commission-de-discipline-les-decisions-du-27-mai-2026) ratified 0–0. The [openfootball record](https://openfootball.github.io/europe/france_2025-26_fr1-full.html) agrees. A full regulation match was never played. Exclude it from played-match form and do not backdate the ruling.
- **NAC Breda v Heerenveen, 10–11 May 2026.** The [KNVB](https://www.knvb.nl/nieuws/betaald-voetbal/vriendenloterij-eredivisie/71803/wedstrijd-nac-breda-sc-heerenveen-definitief) scheduled the remaining minutes for the next day at Heerenveen. [Heerenveen](https://app.sc-heerenveen.nl/nieuws/stormram-willemsen-baalt-na-aparte-wedstrijd-tegen-nac-breda-het-geloof-was-er-nog-wel) confirmed a 2–0 final result for NAC. The [openfootball league file](https://openfootball.github.io/europe/netherlands_2025-26_nl1.html) marks it cancelled. No matching open-licensed final result was verified for redistribution. Keep the discrepancy explicit. For any future inclusion, source a reusable record and make it available only after completion on 11 May.
