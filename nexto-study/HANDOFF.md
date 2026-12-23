# Handoff: can good positioning make up for bad hands in Rocket League?

Written December 23, 2026 by the Claude session that did the work, for the next one. Everything here was run on public replays. **None of the project's own replays have been through it yet.**

## The short version

The project separates decisions (macro, position) from mechanics (micro, hands). It's written for a macro-over-micro player, so the question is what good positioning can win back when your hands are worse than theirs. The method: take real moments from replays, put the bot Nexto in every car, play each moment on many times, and give one side slower reactions to stand in for worse hands.

1. **Good positioning can make up for hands 133 ms slower, but not 267 ms.** In the same dangerous moments, hands 133 ms slower take the chance of conceding from 19% to 30% in 1v1 and from 23% to 31% in 2v2. With the last man in the best of six spots it's 15% and 17%, better than even. At 267 ms slower, the best spot only gets it from 49% to 30% and from 53% to 38%.
2. **Over a whole game it's a harder trade.** Never being caught upfield would win back about two thirds of a 133 ms gap in 1v1 and just under half in 2v2. At 267 ms it wins back less than a fifth. This is an estimate, explained below.
3. **Be back, but not deep.** The best single spot was a quarter of the way from your net to the ball, facing it. Sitting in goal was the worst or close to it, at every hand speed. If someone is already back, dropping deeper makes things worse.
4. **One spot can't be saved by any hands, so it's the one to stay out of.** The ball is going in, nobody can reach it, and nobody is nearer the net than the ball. That is 1% of 2v2 play and 2% of 1v1 play, and you concede 97-100% of the time.
5. **Nexto's odds match what real players conceded.** In every zone of play they land within 10 points in 2v2 and within 5 in 1v1. The zones were set on simulated plays only, so this works as a danger meter that never needed outcome labels.
6. **When goals are lost.** Half of 2v2 goals were already lost 1.5 seconds before they went in. In 1v1 it was 2 seconds.
7. **How long a moment matters.** After about 9 seconds, where everyone was tells you almost nothing about who scores.

## Results

"You" are the side in danger. "Back" means at least one of you is nearer your net than the ball. "133 slower" means your whole side reacts 133 ms later than theirs. Real players' ranges are 95%, found by resampling whole games.

### Slower hands, better position, same moments

Chance of conceding within 6 seconds, over 350 dangerous moments in each mode. Only your last man is moved. In 1v1 that's you.

| Hands | 1v1, where he was | 1v1, a quarter of the way out | 1v1, best of six spots | 2v2, where he was | 2v2, a quarter of the way out | 2v2, best of six spots |
|---|---|---|---|---|---|---|
| Equal | 19 | 12 | 9 | 23 | 15 | 11 |
| 133 ms slower | 30 | 21 | 15 | 31 | 28 | 17 |
| 267 ms slower | 49 | 44 | 30 | 53 | 51 | 38 |

"A quarter of the way out" is on the line from your net to the ball, facing it. The other spots were where he was, 2,000 deeper, in goal, halfway to the ball and three quarters of the way. If the last man had been caught upfield, the best spot cancels even 267 ms in 1v1 (26% against 27% at equal hands) and comes close in 2v2 (39% against 34%).

### Over a whole game

Chance of conceding in any 6 seconds, with each zone weighted by how often it happens.

| Hands | 1v1, positioned as these players were | 1v1, never caught upfield | 2v2, positioned as these players were | 2v2, never caught upfield |
|---|---|---|---|---|
| Equal | 9.0 | 6.5 | 5.7 | 4.6 |
| 133 ms slower | 13.1 | 10.4 | 8.3 | 7.1 |
| 267 ms slower | 19.4 | 17.6 | 16.4 | 15.5 |

"Never caught upfield" is an estimate: it gives every "not back" moment the odds of its "back" twin in the next table. It counts goals against only, not what staying back would cost you in attack.

### Chance of conceding within 6 seconds, by zone

| Zone | 1v1 share of play | 1v1 Nexto: equal / 133 slower / 267 slower | 1v1 real players | 2v2 share | 2v2 Nexto | 2v2 real players |
|---|---|---|---|---|---|---|
| Ball going in, out of reach, not back | 2.0% | 98 / 98 / 99 | 96 (94-97) | 0.9% | 99 / 99 / 100 | 99 (98-100) |
| Ball going in, out of reach, back | 0.3% | 70 / 76 / 89 | 75 (70-79) | 0.5% | 63 / 74 / 90 | 67 (57-76) |
| Ball going in, reachable, not back | 1.3% | 41 / 50 / 66 | 42 (38-47) | 0.4% | 51 / 58 / 74 | 42 (30-56) |
| Ball going in, reachable, back | 2.8% | 20 / 30 / 55 | 23 (21-26) | 4.0% | 14 / 21 / 53 | 21 (16-25) |
| They could score in 3.5 s, not back | 11.2% | 23 / 32 / 40 | 20 (18-21) | 4.3% | 22 / 28 / 39 | 22 (18-26) |
| They could score in 3.5 s, back | 22.5% | 8 / 14 / 27 | 8 (8-9) | 31.9% | 6 / 9 / 21 | 7 (6-8) |
| Everything else | 59.9% | 2 / 4 / 7 | 2 (2-2) | 58.0% | 2 / 3 / 7 | 2 (1-2) |
| *Beaten, ball carried down the middle* (a slice of the "not back" zones) | 0.4% | 56 / 58 / 63 | 47 (43-52) | 0.1% | 51 / 51 / 60 | 50 (30-70) |

The same plays were also run with your hands faster; those columns are in `results/*/tables.json`.

### One thing changed in the same dangerous moment

Chance of conceding within 6 seconds, over 700 moments in 1v1 and 530 in 2v2. Every row starts from equal hands and changes only what it says.

| Change | 1v1 not back | 1v1 back | 2v2 nobody back | 2v2 someone back |
|---|---|---|---|---|
| Equal hands | 28 | 14 | 38 | 15 |
| Hands 133 ms faster | 16 | 8 | 28 | 12 |
| Hands 267 ms faster | 5 | 3 | 15 | 7 |
| Hands 267 ms slower | 49 | 47 | 56 | 53 |
| Last man 1,000 deeper | 19 | 14 | 31 | 17 |
| Last man 2,000 deeper | 18 | 17 | 26 | 23 |
| Last man in goal | 22 | 20 | 32 | 27 |
| Last man 1,000 further up | 43 | 33 | 45 | 34 |

### Real goals rewound and played on from there

| Seconds before the goal | 6 | 5 | 4 | 3 | 2.5 | 2 | 1.5 | 1 | 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| 1v1, average chance of conceding | 16 | 27 | 40 | 53 | 58 | 64 | 74 | 85 | 97 |
| 1v1, goals lost for good by then | 4 | 10 | 21 | 32 | 41 | 53 | 65 | 81 | 96 |
| 2v2, average chance of conceding | 6 | 10 | 15 | 26 | 39 | 49 | 62 | 80 | 95 |
| 2v2, goals lost for good by then | 0 | 1 | 3 | 12 | 20 | 34 | 50 | 75 | 94 |

"Lost for good" means 70% or more from that point on. One second out, 15% of 1v1 goals and 18% of 2v2 goals were still under 50%.

### How much of who concedes is set by the starting moment

The same 3,000 moments, played 10 times each at equal hands.

| Window | 0-2 s | 2-4 s | 4-6 s | 6-9 s | 9-15 s |
|---|---|---|---|---|---|
| 1v1 | 90% | 60% | 34% | 10% | 2% |
| 2v2 | 85% | 40% | 13% | 4% | 0% |

## How sure to be

- **Data.** 1v1: 154 ranked games, 674 minutes, 1,325 goals. The project that collected them asked ballchasing for Platinum 1 to Diamond 1, summer 2022; the files themselves don't show rank. 2v2: 32 games from 2022-2026 (18 private matches, 14 online), 150 minutes, 214 goals, ranks unknown.
- **How the zones were set.** A model was fitted to 47,000 simulated plays from 22 of the 2v2 games, a small tree summarised it, and its cut points were rounded. The simulated 2v2 zone numbers and the one-thing-changed table come from the other 10 games; the carried-ball slice, the rewind and the repeat plays use all 32. The 1v1 study used the same zones unchanged.
- **"Hands" is only reaction delay.** It covers the whole side, so in 2v2 both teammates are slowed, and Nexto doesn't know it is delayed. A 267 ms gap here is not the same as a 267 ms gap between two people.
- **"Best of six spots" is a ceiling.** The spot is picked for each moment on half the simulated plays and scored on the other half, so luck doesn't flatter it, but no player has that hindsight.
- **Thin spots.** The 2v2 "reachable, not back" zone rests on 39 real goals and the 2v2 carried-ball slice on 25.
- **Where Nexto is harsher than people.** In 1v1, with the ball carried at you and you a full second or more further from your net than it is, Nexto concedes 71% (64-79) and real players 57% (48-68).
- **A number that changed.** An earlier write-up gave 45%, falling to 21% with faster hands, for the 2v2 carried-ball slice. That was from 43 moments. Re-run on all 106, it is 51% and 25%, as in the table.

## Files

| File | What it is |
|---|---|
| `nexto_rewind.py` | Stands alone. Point it at a folder of 1v1, 2v2 or 3v3 replays and it shows, goal by goal, when each stopped being saveable |
| `study.py` | The whole study for 1v1 and 2v2: read replays, sort moments into zones, run the five experiments, print the tables |
| `sim.py`, `fastnet.c` | The simulator behind `study.py`, plus a fast version of Nexto's network for CPUs with AMX. On any other CPU it uses torch by itself, at about half the speed |
| `games.json`, `fetch_replays.py` | The 225 replays used, each pinned to an exact version, and the script that downloads them |
| `setup.sh` | Installs everything at the tested versions |
| `results/1v1`, `results/2v2` | Every simulated play behind the tables, and the tables as JSON |

## Running it

```
./setup.sh                                             # already have Nexto? set NEXTO_MODEL to its nexto-model.pt
venv/bin/python study.py report results/1v1            # the tables above, from the saved plays

# your own goals, rewound
venv/bin/python nexto_rewind.py Necto/rlbot-support/Nexto/nexto-model.pt path/to/replays goals.csv

# repeat the study from the same starting moments (a full run overwrites the saved plays; --share 0.1 doesn't)
venv/bin/python fetch_replays.py 1v1
venv/bin/python study.py extract games.json replays results/1v1 --mode 1v1
venv/bin/python study.py facts results/1v1
venv/bin/python study.py zones results/1v1 --share 0.1
venv/bin/python study.py report results/1v1 --quick

# the study on your own replays: a JSON list of {"n": 0, "mode": "2v2", "file": "/path/a.replay"}, a few hundred games at a time
venv/bin/python study.py extract mine.json - data/mine --mode 2v2
```

On two cores with AMX, 6-second plays run at about 200 a second in 1v1 and 90 in 2v2. The 1v1 study took about 35 minutes in all. This was tested from an empty folder on Linux with Python 3.13, and the re-runs landed within noise of the saved results.

## Not done

- **The project's own ranked 2v2 replays.** The best next check is whether the match holds rank by rank, since those come with ranks and these 2v2 games didn't.
- **The four moments a coach flagged as "exposure created".** They aren't in this package.
- **Watching the riskiest moments.** An earlier plan for this project listed four checks: calibration, unseen matches only, watching the 10 moments rated riskiest, and those four coached moments. The first two are done here. The last two aren't.
- **Why, not only when.** The rewind finds when a goal was lost. It doesn't yet say whose decision lost it. The machinery in `study.py change` (move one player, replay, compare) is a start.
- **One slow player with a normal teammate.** That is closer to a real 2v2 game than slowing both. `sim.py` already carries a delay per car, but `play()` only sets one per side.
- **3v3.** `nexto_rewind.py` runs on it, but nothing has been compared with real 3v3 results.

## Things that will trip you up

- **Nexto's licence is CC BY-NC-SA 4.0.** It's fine for research and not for a paid product. The action table and input layout in `nexto_rewind.py`, `sim.py` and `fastnet.c` follow Nexto's own code ([Rolv-Arild/Necto](https://github.com/Rolv-Arild/Necto)), so treat those files as under the same terms.
- **Use torch 2.7.1.** Newer versions dropped the loader Nexto's file needs. The rlgym packages ask for numpy below 2 but run fine on numpy 2; `setup.sh` handles both.
- **Which way is up.** You are blue, attacking +y, with your net at -y. Drawn with +y up, +x is on the left. An early map was mirrored because of this.
- **Moments from one game aren't independent.** Resample whole games for error ranges.
- **The replay converter isn't perfectly repeatable.** Between two runs, up to 6% of 2v2 car rows differ slightly: positions always within 50 units, boost sometimes by more.
- **Made-up starting positions mislead.** An even spread over 23,000 invented 1v1 starts produced a carried ball with a beaten defender only 6 times. That's why the study moved to real moments. An early 1v1 map that seemed to show a solid no-hope triangle came from a single invented carry; real 1v1s don't show one.
