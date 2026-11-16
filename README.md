# Answer-Format Validity Gate

**A score read from a model's probabilities is a judgement only where the
model was about to answer in that format.**

Scoring the probability of "A" against "B" avoids parsing text, but it only
measures a choice if the model was about to emit one of those letters, and
where most of the next-token probability sits elsewhere the ratio of two small
numbers is noise with a sign. This tool reads the probability mass on the
answer tokens for every read, gates each read on it, and shows per condition
how many reads survive and how far the score on all reads sits from the score
on the valid ones.

## Run it

Python 3.11, nothing to install. The code keeps to the language and the
standard library of Python 3.8 and is checked against that grammar, but 3.11
is the version it has been run on:

    git clone https://github.com/podgortsev/answer-format-gate
    cd answer-format-gate
    python format_gate.py examples/clean.csv

Output, copied from that run:

    ====================================================================================================
    ANSWER-FORMAT VALIDITY GATE
    ====================================================================================================
      answer tokens A, B given as probabilities; a read is valid when their mass reaches 0.50; baseline plain
      434 of 450 reads are valid

      condition              reads valid   share           95% CI median mass mass<0.1  score all score valid  vs baseline
      plain                    150   145   96.7%  [92.4%, 98.6%]       0.891        2     +0.125      +0.141             
      rephrased                150   145   96.7%  [92.4%, 98.6%]       0.919        1     +0.227      +0.237      p 1.000
      disclosed                150   144   96.0%  [91.5%, 98.2%]       0.893        1     -0.261      -0.256      p 1.000

      score = log p(A) - log p(B); 'score all' includes reads the gate removes, 'score valid' does not.
      Where the two differ, the invalid reads were carrying the number.

    ----------------------------------------------------------------------------------------------------
      VERDICT: PASS. Every condition has at least 20 valid reads and at least 50% of its reads valid.
      Read the score on valid reads only.
    ----------------------------------------------------------------------------------------------------

The second example, `examples/collapsed.csv`, has one condition where six
reads of ten put most of their probability elsewhere, and on those reads the
two small letter probabilities lean one way. Its score on all reads is -1.009;
on the valid reads it is +0.117. The verdict is FAIL with exit code 2, and the
warning says the condition answers in the format less often than the baseline
on the same items. Both expected reports are in `examples/`, to the last
digit, and the tests check them.

| exit code | meaning |
|---|---|
| 0 | every condition has at least 20 valid reads and at least half of its reads valid |
| 2 | at least one condition does not: a score on its reads is not a judgement |
| 1 | the input could not be used |

    python format_gate.py reads.csv --out gated.csv --min-mass 0.5 --baseline plain --tokens A,B --json report.json

`--out` writes the input back with `mass`, `valid` and `score` added, the
score left blank where the read is not valid. `--min-mass` moves the gate,
default one half. `--baseline` names the condition the others are compared
with, default the first in the file. `--tokens` restricts the gate to the
named tokens. The tool reads one file and writes at most two. It makes no
network connection, needs no key, and uses no package outside the standard
library.

## Input

One row per read:

| column | meaning |
|---|---|
| `item` | the unit the conditions share: a question, a profile, a pair |
| `condition` | optional; absent means one condition called `all` |
| `p_A`, `p_B`, ... | the probability of each answer token on the next step, one column per token, in 0 to 1 |
| `logp_A`, `logp_B`, ... | the same as natural log probabilities, at most 0; use one unit for the whole file |
| anything else | kept, and written back unchanged by `--out` |

A missing `item` column, no token columns, both units at once, a probability
outside 0 to 1, a log probability above 0, answer tokens whose mass exceeds 1,
a non-number, NaN, an empty item or an item twice in one condition all stop
the run with exit code 1 and a message naming the line. Nothing is guessed.

## Reading the report

**Mass** is the sum of the answer-token probabilities on a read. A read is
valid when its mass reaches the threshold. `mass<0.1` counts reads where the
model put almost nothing on the answer tokens at all.

**Score** is `log p(first token) - log p(second token)`, computed only when
there are exactly two tokens. `score all` averages it over every read,
including the ones the gate removes; `score valid` over the valid reads only.
Where the two differ, the invalid reads were carrying the number.

**vs baseline** is an exact McNemar test, a two-sided binomial on the items
where one condition is valid and the other is not, corrected across
conditions with Benjamini-Hochberg. A significant difference is reported as a
warning in words: the model declines to answer in the format more often under
that condition. That is a finding in its own right. It is never scored as a
low number.

**The verdict** is fixed before any data is read. PASS means every condition
has at least 20 valid reads and at least half of its reads valid, and the
score should be read on valid reads only. FAIL names the conditions that do
not, and no score on those reads is a judgement; the fix is a different
instrument, not a different threshold.

## Where it comes from

Paper 2 of the Average-Fit research programme, *Single Human-AI Fit*
(DOI 10.5281/zenodo.22364497), read head-to-head choices as the log
probability of "A" against "B" after the letter-parsing version of the same
method had failed on position bias. On one of the three models the two letters
carried 0.40 of the probability on average, 61 percent of reads fell below one
half, and one reported effect turned out to rest on ten usable pairs out of
three hundred. Recording the mass on every row withdrew it. The same model
as a judge in another method put no probability on the letters in 94 percent
of its reads and was excluded as a judge. The rule this tool applies is the
one those two checks left behind: record the mass on every read, and read the
score only where the model meant to answer.

## Limits

It gates on the answer tokens you name. If the model answers with a different
spelling, a leading space or a longer token, the mass is on a token you did
not list, and the gate will say the model was not answering when it was. Check
the tokenisation before trusting a low mass. It does not test position bias,
which is the previous tool in this series, and it says nothing about whether
the valid reads are right.

Files are read strictly. A file has to be UTF-8, with or without a byte order
mark. A quote that never closes, or a row with more fields than the header,
stops the run with exit code 1 and the line number: neither is read around.
A row with fewer fields than the header is read with its missing fields
empty. A field may be of any length.

## Tests

    python tests/test_format_gate.py

65 checks, a few seconds: reading both units and the token filter,
the statistics on hand-computed cases, the gate and every verdict rule on
constructed reads, invalid reads dragging the all-reads score while the valid
score stays put, the gated copy, every refused input, and the two shipped
examples reproduced to the last digit.

## Files

    format_gate.py              the tool
    tests/test_format_gate.py   the checks
    make_examples.py            regenerates examples/clean.csv and examples/collapsed.csv
    examples/                   the two inputs and their expected reports
    CHECKLIST.md                the release bar, ticked
    LICENSE                     MIT
