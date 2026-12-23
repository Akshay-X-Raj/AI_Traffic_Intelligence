# E8 query interface: the held-out test set (to be written by the team)

The query box in the dashboard turns a typed question into an **intent** and **slots**. To measure it honestly
(blueprint 10.8, Table R10), one team member writes **100–150 test questions by hand** and labels them. The parser's
template sentences (`train_templated.jsonl`, synthetic) were written by the developer, so the test questions must come
from a team member who has **not** looked at those templates or at the parser's patterns in `src/nlp/nl_query.py`.

## What to do

1. Open `test_queries.csv` in Excel or a text editor (UTF-8). Keep the header row.
2. Add one row per question. Write questions the way a real user would type them: short and long, polite and terse,
   typos, lower case, missing words, different orders ("to X from Y"), times written different ways.
   Aim for roughly: 40 % route, 15 % travel time, 20 % traffic, 15 % incidents, 10 % other / off-topic.
   Include on purpose: some questions with a missing start or destination, some places outside the area
   (e.g. a city in another state), some with two avoid wishes, some with a time.
3. Fill the label columns for each row (what the question **means**, not what you think the program will output).
4. Check the file: `.venv\Scripts\python -m src.nlp.nlq_eval --check` (it lists format problems; fix them).
5. Score it: `.venv\Scripts\python -m src.nlp.nlq_eval` → `results/nlq/nlq_eval.md`. Do **not** change the questions
   or labels after you have seen the scores.

## Columns

| Column | What to put |
|---|---|
| `id` | q001, q002, … (unique) |
| `author` | your name (the person who wrote the question) |
| `text` | the question exactly as a user would type it |
| `intent` | one of `route_query` (wants a route), `eta_query` (wants a travel time), `traffic_status` (asks how traffic is), `incident_query` (asks about accidents, crashes, closures), `fallback` (anything else) |
| `origin` | start place of a route or travel-time question, as written in the question (e.g. `Cupertino`, `Meridian Ave`, `85/101`); empty if not said |
| `destination` | end place of a route or travel-time question; empty if not said |
| `location` | the place a traffic or incident question is about (a city, street, interchange or freeway such as `US 101`); empty if the question is about the whole network |
| `depart_time` | `now` if the question says now; `+20m` for "in 20 minutes" (`+60m` for "in an hour"); `HH:MM` 24-hour for a clock time ("5:30 pm" → `17:30`, "8 am" → `08:00`); empty if no time |
| `preference` | `fastest` or `shortest` only if the question says so; empty otherwise |
| `avoid` | items the question asks to avoid, separated by `;`: `congestion` (traffic, jams), `incidents` (accidents, crashes), `highways` (freeways, highways); empty if none |

Places are matched to the area's place list, so `San Jose`, `san jose` and `downtown San Jose` all count as the same
place. A place outside the San Jose freeway area is still written as the user wrote it (the parser should then say it
does not know it).

## Format examples (do NOT copy these into the test set)

| text | intent | origin | destination | location | depart_time | preference | avoid |
|---|---|---|---|---|---|---|---|
| `quickest way from campbell to the airport blvd exit, no accidents pls` | route_query | campbell | Airport Blvd |  |  | fastest | incidents |
| `hows 280 looking` | traffic_status |  |  | I-280 |  |  |  |

The results are reported as measured on a small, self-authored set, next to the synopsis targets
(intent accuracy ≥ 0.90, slot F1 ≥ 0.88).
