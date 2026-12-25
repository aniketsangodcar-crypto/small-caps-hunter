# Small Caps Hunter

Screens NSE small caps (₹500 to ₹5,000 crore) every weekday evening and puts the results on one page.

**Page:** https://aniketsangodcar-crypto.github.io/small-caps-hunter/

> For education only. Not SEBI-registered investment advice. It never places orders.

## The four hunts

| Hunt | Looks for | How sure are we? |
|---|---|---|
| **Steady mix** | Cheap on normal profit, rising share price, improving accounts. One third each, 25 stocks | Best research support of the three; this exact recipe is unproven |
| **Early growth** | Sales up 15%+ in recent quarters, good return on capital, low debt, real cash, not in a downtrend | Weak: past growth predicts little by itself |
| **Breakouts** | New 120-session closing high on 1.5x volume in a rising trend, with an exit price | Many fail; the exit price limits each loss |
| **Tiny Titans** | ₹200 to ₹2,300 crore, market value below a year's sales, then the 25 biggest 52-week gains | See the Backtest tab; ignores profit and debt |

Every stock must trade at least ₹1 crore on a typical day and have no more than 20% of promoter shares pledged. Banks and
lenders are left out of the first two hunts because their accounts don't compare. All settings are in `rules.yaml`.

## How it runs

`.github/workflows/hunt.yml` runs at about 18:47 IST, Monday to Friday. It uses its own data and shares nothing with any other repo:

- **Stock list:** NSE
- **Prices:** Yahoo Finance, two years, adjusted for splits and dividends. NSE's daily file fills any session Yahoo is missing
- **Accounts:** Screener.in, re-read weekly for companies near the size range
- **Surveillance (ASM/GSM):** NSE, when it allows the request; the page says so when it doesn't

If too little data arrives, nothing is published and the previous page stays up.
Run it now: Actions > Hunt > Run workflow. Offline checks: `python -m pytest`.

## Track record

`ledger/ledger.json` freezes each month's lists and every breakout. Results use the **next** day's close as the buying price and are
compared with every eligible stock. They are before costs. Old entries are never edited to look better.

## Backtest

`python -m backtest.run` (workflow: Backtest) tests Tiny Titans on NSE's own daily files since 2010, including companies that later vanished.
Sales figures start in March 2015, so the full rule is tested from June 2015 and only size and price strength before that.
The rules were committed before the first run.

## Known limits

- Yahoo and Screener can be wrong or late. Accounts can be up to a week old, so check the company's filing.
- Very small companies can be hard to sell, and gaps can jump past an exit price.
- Promoter pledges come from Screener's quarterly figure, so a pledge made since then is missed until the next filing.
- NSE main-board stocks only: no SME or BSE-only companies.
- Changing `rules.yaml` changes later lists, so judge the record from the date of the last change.
